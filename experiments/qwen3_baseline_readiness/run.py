"""Single frozen inference-only screen. Never invoked by CPU staging.

Requires separate GPU execution authorization and an external provider monitor.
"""

import argparse
import hashlib
import json
import os
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def split_completion(ids, eos_ids):
    for index, value in enumerate(ids):
        if value in eos_ids:
            return ids[: index + 1], False
    return ids, True


def completion_status(ids, eos_ids, deadline_stopped):
    tokens, no_eos = split_completion(ids, eos_ids)
    if not no_eos:
        return tokens, "native_eos"
    if len(tokens) == 192:
        return tokens, "token_cap"
    return tokens, "deadline_interrupted" if deadline_stopped else "unexpected_interruption"


def impossible(rows, groups):
    n = len(rows)
    remaining = 64 - n
    totals = {key: sum(row["score"][key] for row in rows) for key in ["D", "E", "F"]}
    truncated = sum(row["truncated"] for row in rows)
    mixed = sum(len(set(g["rewards"])) == 2 for g in groups)
    failed = []
    if totals["F"] + remaining < 58:
        failed.append("F cannot reach 58/64")
    if truncated > 3:
        failed.append("truncations exceed 3/64")
    for key, lower in [("D", 13), ("E", 7)]:
        if totals[key] > 57 or totals[key] + remaining < lower:
            failed.append(f"{key} cannot reach {lower}–57/64")
    if mixed + 16 - len(groups) < 4:
        failed.append("mixed groups cannot reach 4/16")
    return failed


def verify_artifacts(snapshot, weights, manifest):
    meta = json.loads((HERE / "upstream_metadata.json").read_text())
    if manifest["model"] != meta["model"] or manifest["revision"] != meta["revision"]:
        raise ValueError("Wrong checkpoint/revision")
    expected = {f["rfilename"]: f for f in meta["siblings"]}
    required = {
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "merges.txt",
        "vocab.json",
        "model.safetensors.index.json",
    }
    required |= {n for n in expected if n.endswith(".safetensors")}
    if set(manifest["files"]) != required:
        raise ValueError("Incomplete checkpoint manifest")
    for name in sorted(required):
        path = (weights if name.endswith(".safetensors") else snapshot) / name
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        entry = expected[name]
        if digest != manifest["files"][name]["sha256"] or path.stat().st_size != entry["size"]:
            raise ValueError(f"Artifact drift: {name}")
        if "lfs" in entry:
            if digest != entry["lfs"]["sha256"]:
                raise ValueError(f"Upstream SHA mismatch: {name}")
        else:
            content = path.read_bytes()
            if (
                hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
                != entry["blobId"]
            ):
                raise ValueError(f"Upstream blob mismatch: {name}")
    return meta


def execute(args):
    # Approval is checked before heavy imports, CUDA access or model construction.
    approval = json.loads(args.approval.read_text())
    required = [
        "investigator_approved",
        "free_only",
        "paid_scaling_disabled",
        "external_monitor_active",
        "native_timeout_configured",
    ]
    if approval.get("scope") != "qwen3_frozen_baseline_inference_only" or not all(
        approval.get(k) is True for k in required
    ):
        raise RuntimeError("Separate GPU execution approval/monitoring required")
    if approval.get("allocated_cards") != 2 or approval.get("native_timeout_seconds") != 3000:
        raise RuntimeError("Expected monitored two-card T4 allocation and 3000-second timeout")
    if approval.get("cancel_after_submission_seconds") != 3300:
        raise RuntimeError("Expected independent cancellation by submission+3300 seconds")
    started = approval["submission_epoch"]  # Conservative clock includes boot/queue/setup.
    deadline = min(started + 3600 - 120, started + 3000 - 120)
    if not 0 <= time.time() - started < 3000:
        raise RuntimeError("Invalid/expired execution window")
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "0" or int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise RuntimeError("One process/visible card; count both allocated cards externally")
    manifest = json.loads(args.manifest.read_text())
    meta = verify_artifacts(args.snapshot, args.weights, manifest)
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    from experiments.outcome_probe.probe import load_bank, validate_cpu
    from experiments.statistical_verifier.verifier import Reference, evaluate

    validate_cpu()
    import importlib.metadata

    for name, version in {
        "torch": "2.8.0",
        "transformers": "4.56.2",
        "numpy": "2.2.6",
        "scipy": "1.16.3",
    }.items():
        if importlib.metadata.version(name).split("+")[0] != version:
            raise RuntimeError(f"Unverified inference package: {name}")
    import torch
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        GenerationConfig,
        StoppingCriteria,
        StoppingCriteriaList,
        set_seed,
    )

    if (
        sys.version_info[:2] != (3, 11)
        or torch.version.cuda != "12.8"
        or torch.cuda.device_count() != 1
        or torch.cuda.get_device_capability(0) != (7, 5)
    ):
        raise RuntimeError("Expected one visible T4")

    def guard():
        if time.time() >= deadline:
            raise RuntimeError("Monitored work deadline reached")
        telemetry = json.loads(args.telemetry.read_text())
        if not 0 <= time.time() - telemetry["last_sample_epoch"] <= 5:
            raise RuntimeError("Lost fresh external telemetry")
        peaks = telemetry["peak_gib_per_allocated_device"]
        counts = telemetry["samples_per_allocated_device"]
        if len(peaks) != 2 or len(counts) != 2 or min(counts) < 1 or max(peaks) > 12.5:
            raise RuntimeError("Missing all-card telemetry or memory guard exceeded")
        if torch.cuda.max_memory_reserved() > 12.5 * 2**30:
            raise RuntimeError("Allocator memory guard exceeded")

    class Deadline(StoppingCriteria):
        triggered = False

        def __call__(self, input_ids, scores, **kwargs):
            self.triggered = self.triggered or time.time() >= deadline
            return self.triggered

    args.output.mkdir()  # New path required; never overwrite historical records.
    rows, groups = [], []
    receipt = {
        "status": "RUNNING",
        "model": meta["model"],
        "revision": meta["revision"],
        "seed": 57001,
        "planned_responses": 64,
        "planned_groups": 16,
        "rows": rows,
        "groups": groups,
        "optimizer_updates": 0,
        "submission_epoch": started,
        "packages": {
            n: importlib.metadata.version(n) for n in ["torch", "transformers", "numpy", "scipy"]
        },
    }

    def persist(status):
        receipt.update(
            status=status,
            observed_responses=len(rows),
            observed_groups=len(groups),
            completed_responses=sum(row["completed"] for row in rows),
            completed_groups=sum(group["completed"] for group in groups),
            interrupted_responses=sum(not row["completed"] for row in rows),
            last_record_epoch=time.time(),
        )
        temporary = args.output / "results.tmp"
        temporary.write_text(json.dumps(receipt, indent=2, allow_nan=False) + "\n")
        temporary.replace(args.output / "results.json")

    try:
        guard()
        bank = load_bank()
        prompts = json.loads((HERE.parent / "outcome_probe/prompts.json").read_text())
        tokenizer = AutoTokenizer.from_pretrained(
            args.snapshot, local_files_only=True, trust_remote_code=False
        )
        rendered = [
            tokenizer.apply_chat_template(p, tokenize=False, add_generation_prompt=True)
            for p in prompts
        ]
        lengths = [len(tokenizer(t, add_special_tokens=False)["input_ids"]) for t in rendered]
        if max(lengths) > 1024:
            raise RuntimeError("Native prompt exceeds frozen cap")
        receipt["native_prompt_lengths"] = lengths
        receipt["rendered_sha256"] = [hashlib.sha256(t.encode()).hexdigest() for t in rendered]
        gen = GenerationConfig.from_pretrained(args.snapshot, local_files_only=True)
        if gen.eos_token_id != [151645, 151643] or gen.pad_token_id != 151643:
            raise RuntimeError("Native EOS/pad drift")
        gen.update(
            max_new_tokens=192,
            do_sample=True,
            temperature=1.0,
            top_p=1.0,
            top_k=0,
            min_p=None,
            repetition_penalty=1.0,
            use_cache=True,
        )
        # Weight files stay on the existing mount; a temporary view contains only symlinks.
        with tempfile.TemporaryDirectory(prefix="qwen3-snapshot-") as directory:
            view = Path(directory)
            for name in manifest["files"]:
                source = (args.weights if name.endswith(".safetensors") else args.snapshot) / name
                (view / name).symlink_to(source.resolve())
            model = (
                AutoModelForCausalLM.from_pretrained(
                    view,
                    local_files_only=True,
                    trust_remote_code=False,
                    use_safetensors=True,
                    torch_dtype=torch.float16,
                    attn_implementation="sdpa",
                )
                .to("cuda")
                .eval()
            )
        guard()
        set_seed(57001)
        for item, text in zip(bank, rendered, strict=True):
            guard()
            encoded = tokenizer([text] * 4, return_tensors="pt", add_special_tokens=False).to(
                "cuda"
            )
            t = time.monotonic()
            receipt["inflight"] = {
                "id": item["id"],
                "slots": [1, 2, 3, 4],
                "started_epoch": time.time(),
            }
            persist("RUNNING")
            stopping = Deadline()
            with torch.inference_mode():
                result = model.generate(
                    **encoded,
                    generation_config=gen,
                    # 4.56.2 replaces global-default config fields with model defaults.
                    # Explicit kwargs take precedence over that fallback.
                    temperature=1.0,
                    top_p=1.0,
                    stopping_criteria=StoppingCriteriaList([stopping]),
                )
            tokens = result[:, encoded["input_ids"].shape[1] :].tolist()
            if len(tokens) != 4:
                raise RuntimeError("Expected exactly four returned rows; no refill")
            rewards = []
            for slot, token_ids in enumerate(tokens, 1):
                ids, stop_reason = completion_status(
                    token_ids, gen.eos_token_id, stopping.triggered
                )
                truncated = stop_reason == "token_cap"
                completed = stop_reason in ("native_eos", "token_cap")
                actual = tokenizer.decode(ids, skip_special_tokens=True)
                score = evaluate(
                    actual, Reference(**item["reference"]), truncated=(truncated or not completed)
                )
                rows.append(
                    {
                        "id": item["id"],
                        "slot": slot,
                        "token_ids": ids,
                        "text": actual,
                        "raw_text": tokenizer.decode(ids, skip_special_tokens=False),
                        "truncated": truncated,
                        "stop_reason": stop_reason,
                        "completed": completed,
                        "score": score,
                    }
                )
                rewards.append(score["D"])
            groups.append(
                {
                    "id": item["id"],
                    "rewards": rewards,
                    "generation_seconds": time.monotonic() - t,
                    "generated_tokens": sum(len(row["token_ids"]) for row in rows[-4:]),
                    "completed": all(row["completed"] for row in rows[-4:]),
                }
            )
            receipt["inflight"] = None
            persist("RUNNING")
            if not groups[-1]["completed"]:
                raise RuntimeError("Generation interrupted; no completed group or further sampling")
            receipt["impossible_gates"] = impossible(rows, groups)
            persist("RUNNING")
            guard()
            if receipt["impossible_gates"]:
                persist("GATE_FAILED_STOPPED_NO_RESAMPLING")
                return
            if len(groups) < 16:
                # Extrapolate the slowest observed call to full 4×192-token groups.
                # Operational estimate only; future slowdown remains possible.
                forecast = 60 + (16 - len(groups)) * max(
                    g["generation_seconds"] * 768 / max(1, g["generated_tokens"]) for g in groups
                )
                receipt["remaining_forecast_seconds"] = forecast
                if time.time() - started + 1.25 * forecast + 120 > 3600:
                    raise RuntimeError("Remaining-work forecast exceeds monitored two-card budget")
        persist("PASS_PENDING_EXTERNAL_RELEASE_AUDIT")
    except BaseException as exc:
        receipt["error"] = f"{type(exc).__name__}: {exc}"
        persist("OPERATIONAL_STOP_PENDING_EXTERNAL_RELEASE_AUDIT")
        raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ["approval", "manifest", "snapshot", "weights", "telemetry", "output"]:
        parser.add_argument("--" + name, type=Path, required=True)
    execute(parser.parse_args())
