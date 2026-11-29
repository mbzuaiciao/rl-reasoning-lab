"""Approved, single-run EXP-020 Stage 1 inference; no downloads or weight updates.

Keep the original blocked preflight runner/freeze intact. Prepare verifies the
local checkpoint and loads it without decoding. Run requires the committed full
freeze, creates an exclusive journal and never retries or resumes sampling.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import resource
import signal
import subprocess
from collections import Counter
from datetime import datetime
from pathlib import Path
from time import monotonic

if __package__:
    from . import exp20_reward_feasibility as pilot
else:
    import exp20_reward_feasibility as pilot

DIRECTORY = pilot.DIRECTORY
BUDGET = 1800
CONTEXT = 4096
TEMPLATE_DATE = "2026-11-28"
PACKAGES = ("torch", "transformers", "numpy", "safetensors", "tokenizers", "huggingface-hub")
SETTINGS = dict(
    max_new_tokens=256,
    do_sample=True,
    temperature=0.8,
    top_p=0.95,
    top_k=0,
    repetition_penalty=1.0,
    num_beams=1,
    eos_token_id=128012,
    pad_token_id=128004,
    bos_token_id=128000,
    use_cache=True,
)


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def save_new(path, data):
    with path.open("x") as handle:
        json.dump(data, handle, indent=2)
        handle.write("\n")


def runtime():
    return dict(
        python=platform.python_version(),
        platform=platform.platform(),
        packages={p: importlib.metadata.version(p) for p in PACKAGES},
        device="cpu",
        dtype="float32",
        attention="sdpa",
        threads=4,
        interop_threads=1,
        deterministic_algorithms=True,
        transformers_offline=True,
        trust_remote_code=False,
    )


def setup():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import torch

    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(200000)
    return torch


def load_model(snapshot, torch):
    from transformers import AutoModelForCausalLM

    model, info = AutoModelForCausalLM.from_pretrained(
        snapshot,
        local_files_only=True,
        trust_remote_code=False,
        dtype=torch.float32,
        use_safetensors=True,
        attn_implementation="sdpa",
        output_loading_info=True,
    )
    if any(
        info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    ):
        raise ValueError(f"Nonexact checkpoint load: {info}")
    model.eval().requires_grad_(False)
    if model.__class__.__name__ != "SmolLM3ForCausalLM":
        raise ValueError("Unexpected model architecture")
    if any(p.device.type != "cpu" or p.dtype != torch.float32 for p in model.parameters()):
        raise ValueError("Model device/dtype mismatch")
    return model, info


def rendered_prompts(snapshot):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        snapshot, local_files_only=True, trust_remote_code=False
    )
    if tokenizer.chat_template != (snapshot / "chat_template.jinja").read_text():
        raise ValueError("Checkpoint chat template mismatch")
    rows = []
    fixed_date = datetime.fromisoformat(TEMPLATE_DATE)
    fixture = json.loads((DIRECTORY / "graphs.json").read_text())
    for graph in fixture:
        rendered = tokenizer.apply_chat_template(
            graph["messages"],
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
            strftime_now=fixed_date.strftime,
        )
        ids = tokenizer.encode(rendered, add_special_tokens=False)
        if len(ids) + SETTINGS["max_new_tokens"] > CONTEXT:
            raise ValueError("Prompt exceeds frozen context budget")
        rows.append(
            dict(
                graph=graph["id"],
                rendered_prompt=rendered,
                prompt_sha256=hashlib.sha256(rendered.encode()).hexdigest(),
                input_ids=ids,
                prompt_tokens=len(ids),
            )
        )
    return tokenizer, rows


def checkpoint_manifest(snapshot, upstream):
    """Verify every cached configuration/tokenizer blob and both LFS shards."""
    if (
        upstream["sha"] != pilot.REVISION
        or upstream.get("cardData", {}).get("license") != "apache-2.0"
    ):
        raise ValueError("Upstream revision/license mismatch")
    index = json.loads((snapshot / "model.safetensors.index.json").read_text())
    names = sorted(set(index["weight_map"].values()))
    names += [
        "config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
        "model.safetensors.index.json",
    ]
    upstream_files = {f["rfilename"]: f for f in upstream["siblings"]}
    files = {}
    for name in names:
        path, expected = snapshot / name, upstream_files[name]
        size, sha = path.stat().st_size, digest(path)
        if "lfs" in expected:
            if sha != expected["lfs"]["sha256"] or size != expected["lfs"]["size"]:
                raise ValueError(f"Pinned LFS mismatch: {name}")
            identity = dict(lfs_sha256=expected["lfs"]["sha256"])
        else:
            content = path.read_bytes()
            blob = hashlib.sha1(b"blob " + str(len(content)).encode() + b"\0" + content).hexdigest()
            if blob != expected["blobId"]:
                raise ValueError(f"Pinned metadata blob mismatch: {name}")
            identity = dict(git_blob_sha1=blob)
        files[name] = dict(sha256=sha, bytes=size, **identity)
    # Validate the complete tensor-to-shard map without allocating model weights.
    from safetensors import safe_open

    tensors = {}
    for name in sorted(set(index["weight_map"].values())):
        with safe_open(snapshot / name, framework="pt", device="cpu") as handle:
            for key in handle.keys():
                if key in tensors:
                    raise ValueError("Duplicate tensor across shards")
                tensors[key] = name
    if tensors != index["weight_map"]:
        raise ValueError("Incomplete tensor index")
    from transformers import GenerationConfig

    return dict(
        model=pilot.MODEL,
        revision=pilot.REVISION,
        tokenizer_revision=pilot.REVISION,
        license="apache-2.0",
        license_source=f"https://huggingface.co/{pilot.MODEL}/blob/{pilot.REVISION}/README.md",
        files=files,
        indexed_tensor_count=len(tensors),
        indexed_weight_bytes=index["metadata"]["total_size"],
        runtime=runtime(),
        generation=SETTINGS,
        generation_effective=GenerationConfig(**SETTINGS).to_dict(),
        context=CONTEXT,
        budget_seconds=BUDGET,
        template=dict(
            enable_thinking=False,
            add_generation_prompt=True,
            strftime_now=TEMPLATE_DATE,
            date_override_only=True,
        ),
        parameter_updates=0,
    )


def prepare(snapshot):
    pilot.verify_freeze()
    upstream = json.loads((snapshot / "upstream_metadata.json").read_text())
    started = monotonic()
    manifest = checkpoint_manifest(snapshot, upstream)
    torch = setup()
    model, info = load_model(snapshot, torch)
    tokenizer, prompts = rendered_prompts(snapshot)
    receipt = dict(
        status="PASS",
        class_name=type(model).__name__,
        parameter_count=sum(p.numel() for p in model.parameters()),
        trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
        loading_info=info,
        dtype=str(next(model.parameters()).dtype),
        max_prompt_tokens=max(p["prompt_tokens"] for p in prompts),
        eos_token_id=tokenizer.eos_token_id,
        seconds=monotonic() - started,
        peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        model_forward_calls=0,
        generation_calls=0,
        fixture_checks=pilot.check_fixture(json.loads((DIRECTORY / "graphs.json").read_text())),
    )
    if tokenizer.eos_token_id != SETTINGS["eos_token_id"]:
        raise ValueError("Tokenizer EOS differs from frozen generation settings")
    save_new(DIRECTORY / "model_manifest.json", manifest)
    save_new(DIRECTORY / "rendered_prompts.json", prompts)
    save_new(DIRECTORY / "model_load_preflight.json", receipt)
    print(json.dumps(receipt), flush=True)


def verify_freeze(require_commit=False):
    pilot.verify_freeze()
    frozen = json.loads((DIRECTORY / "stage1_freeze.json").read_text())
    for name, expected in frozen.items():
        if digest(pilot.ROOT / name) != expected:
            raise ValueError(f"Stage 1 frozen file mismatch: {name}")
    if require_commit:
        # Require the exact frozen bytes in HEAD, including the manifest itself.
        names = [*frozen, "experiments/exp20/stage1_freeze.json"]
        for name in names:
            committed = subprocess.check_output(["git", "show", f"HEAD:{name}"], cwd=pilot.ROOT)
            if committed != (pilot.ROOT / name).read_bytes():
                raise ValueError(f"Not committed before sampling: {name}")
    return frozen


def verify_checkpoint(snapshot, manifest):
    for name, expected in manifest["files"].items():
        path = snapshot / name
        if path.stat().st_size != expected["bytes"] or digest(path) != expected["sha256"]:
            raise ValueError(f"Frozen checkpoint mismatch: {name}")
    if runtime() != manifest["runtime"] or SETTINGS != manifest["generation"]:
        raise ValueError("Frozen runtime or generation configuration changed")


def diagnostics(rows, fixture):
    summary = pilot.summarize(rows, fixture)
    n = len(rows)
    summary.update(
        parseable_fraction=summary["parseable"] / n if n else None,
        malformed_fraction=summary["malformed"] / n if n else None,
        truncated_fraction=summary["truncated"] / n if n else None,
        final_answer_correct=sum(r["final_answer_correct"] for r in rows),
        valid_prefix_edges=sum(r["valid_prefix_length"] for r in rows),
        failures=dict(sorted(Counter(r["failure"] for r in rows).items())),
        prompt_tokens=sum(r["prompt_tokens"] for r in rows),
        generated_tokens=sum(r["generated_tokens"] for r in rows),
    )
    for band in summary["difficulty"]:
        subset = [r for r in rows if r["depth"] == band["depth"]]
        band.update(
            completions=len(subset),
            successes=sum(r["reward"] for r in subset),
            parseable=sum(r["parseable"] for r in subset),
            truncated=sum(r["stop_reason"] == "limit" for r in subset),
        )
    return summary


def sample(model, tokenizer, torch, fixture, prompts, journal, report):
    from transformers import GenerationConfig

    config = GenerationConfig(**SETTINGS)
    for graph, prompt in zip(fixture, prompts, strict=True):
        if graph["id"] != prompt["graph"]:
            raise ValueError("Frozen prompt order mismatch")
        ids = torch.tensor([prompt["input_ids"]], dtype=torch.long)
        for seed in graph["seeds"]:
            torch.manual_seed(seed)
            started = monotonic()
            report["attempted_slots"] += 1
            report["active_slot"] = dict(graph=graph["id"], seed=seed)
            with torch.inference_mode():
                output = model.generate(
                    ids, attention_mask=torch.ones_like(ids), generation_config=config
                )[0, ids.shape[1] :]
            tokens = output.tolist()
            text = tokenizer.decode(
                tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            row = dict(
                graph=graph["id"],
                depth=graph["depth"],
                seed=seed,
                completion=text,
                completion_sha256=hashlib.sha256(text.encode()).hexdigest(),
                token_ids=tokens,
                generated_tokens=len(tokens),
                prompt_tokens=prompt["prompt_tokens"],
                prompt_sha256=prompt["prompt_sha256"],
                stop_reason="eos" if tokens and tokens[-1] == SETTINGS["eos_token_id"] else "limit",
                elapsed_seconds=monotonic() - started,
                **pilot.evaluate(text, pilot.example(graph)),
            )
            journal.write(json.dumps(row) + "\n")
            journal.flush()
            os.fsync(journal.fileno())
            report["rows"].append(row)
            report["active_slot"] = None
        print(f"{graph['id']}: 8/8 completed", flush=True)


def deadline(_signal, _frame):
    raise TimeoutError("Frozen 1,800-second model-load + sampling deadline reached")


def run(snapshot, output):
    frozen = verify_freeze(require_commit=True)
    manifest = json.loads((DIRECTORY / "model_manifest.json").read_text())
    verify_checkpoint(snapshot, manifest)
    fixture = json.loads((DIRECTORY / "graphs.json").read_text())
    pilot.check_fixture(fixture)
    # Exclusive journal is the one-run lock. Never resume or choose a second output.
    lock = DIRECTORY / "sampling_attempt.json"
    save_new(
        lock,
        dict(
            output=str(output),
            source_commit=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=pilot.ROOT, text=True
            ).strip(),
        ),
    )
    report = dict(
        experiment="EXP-020",
        model=pilot.MODEL,
        revision=pilot.REVISION,
        frozen=frozen,
        source_commit=json.loads(lock.read_text())["source_commit"],
        status="INCONCLUSIVE",
        reason="Sampling interrupted",
        rows=[],
        attempted_slots=0,
        active_slot=None,
        training_steps=0,
        budget_seconds=BUDGET,
        stop_reason="interrupted",
    )
    started = monotonic()
    old_handler = signal.signal(signal.SIGALRM, deadline)
    # Create both outputs before any model load or generation. No overwrite/retry.
    with output.open("x") as handle, output.with_suffix(".jsonl").open("x") as journal:
        signal.alarm(BUDGET)
        try:
            torch = setup()
            model_started = monotonic()
            model, info = load_model(snapshot, torch)
            tokenizer, prompts = rendered_prompts(snapshot)
            if prompts != json.loads((DIRECTORY / "rendered_prompts.json").read_text()):
                raise ValueError("Rendered checkpoint prompts changed")
            report["model_load_seconds"] = monotonic() - model_started
            report["loading_info"] = info
            sample(model, tokenizer, torch, fixture, prompts, journal, report)
            report["stop_reason"] = "complete"
        except (TimeoutError, OSError, ValueError, RuntimeError, KeyboardInterrupt) as exc:
            report["stop_reason"] = f"{type(exc).__name__}: {exc}"
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)
            report["elapsed_seconds"] = monotonic() - started
            report["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            report["summary"] = diagnostics(report["rows"], fixture)
            report["status"] = report["summary"]["status"]
            report["reason"] = (
                "Single frozen Stage 1 run ended; no follow-up sampling or training."
                if report["stop_reason"] == "complete"
                else report["stop_reason"]
            )
            json.dump(report, handle, indent=2)
            handle.write("\n")
    print(
        json.dumps(
            {k: report[k] for k in ("status", "stop_reason", "attempted_slots", "elapsed_seconds")}
        ),
        flush=True,
    )


def replay(path):
    """Recompute every reward and group metric without new model inference."""
    report = json.loads(path.read_text())
    if report["frozen"] != verify_freeze():
        raise ValueError("Saved freeze mismatch")
    fixture = json.loads((DIRECTORY / "graphs.json").read_text())
    prompts = json.loads((DIRECTORY / "rendered_prompts.json").read_text())
    # Replay text/token consistency using the already pinned tokenizer only.
    from transformers import AutoTokenizer

    snapshot = (
        Path.home()
        / ".cache/huggingface/hub"
        / "models--HuggingFaceTB--SmolLM3-3B"
        / "snapshots"
        / pilot.REVISION
    )
    manifest = json.loads((DIRECTORY / "model_manifest.json").read_text())
    for name in (
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
    ):
        if digest(snapshot / name) != manifest["files"][name]["sha256"]:
            raise ValueError("Replay tokenizer mismatch")
    tokenizer = AutoTokenizer.from_pretrained(
        snapshot, local_files_only=True, trust_remote_code=False
    )
    for row in report["rows"]:
        g = next(g for g in fixture if g["id"] == row["graph"])
        p = next(p for p in prompts if p["graph"] == row["graph"])
        score = json.loads(json.dumps(pilot.evaluate(row["completion"], pilot.example(g))))
        if any(row[k] != v for k, v in score.items()):
            raise ValueError("Replayed reward/path mismatch")
        if (
            row["prompt_sha256"] != p["prompt_sha256"]
            or row["prompt_tokens"] != p["prompt_tokens"]
            or row["generated_tokens"] != len(row["token_ids"])
            or not 0 < row["generated_tokens"] <= SETTINGS["max_new_tokens"]
            or row["completion_sha256"] != hashlib.sha256(row["completion"].encode()).hexdigest()
            or row["completion"]
            != tokenizer.decode(
                row["token_ids"], skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            or row["stop_reason"]
            != ("eos" if row["token_ids"][-1] == SETTINGS["eos_token_id"] else "limit")
        ):
            raise ValueError("Replayed token/prompt/stop mismatch")
    if report["summary"] != diagnostics(report["rows"], fixture):
        raise ValueError("Replayed summary mismatch")
    if report["status"] != report["summary"]["status"]:
        raise ValueError("Replayed gate mismatch")
    journal = [json.loads(line) for line in path.with_suffix(".jsonl").read_text().splitlines()]
    if journal != report["rows"]:
        raise ValueError("Journal mismatch")
    return dict(
        status="PASS",
        rows=len(report["rows"]),
        gate=report["status"],
        raw_sha256=digest(path),
        inference_calls=0,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("prepare", "run", "replay"))
    parser.add_argument("--snapshot", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.mode == "prepare":
        if not args.snapshot:
            parser.error("prepare requires --snapshot")
        prepare(args.snapshot)
    elif args.mode == "run":
        if not args.snapshot or not args.output:
            parser.error("run requires --snapshot and --output")
        run(args.snapshot, args.output)
    else:
        if not args.output:
            parser.error("replay requires --output")
        print(json.dumps(replay(args.output)), flush=True)


if __name__ == "__main__":
    main()
