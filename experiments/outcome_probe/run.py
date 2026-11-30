"""Prepared entry point only. Heavy imports/model work occur after admission.

Standard TRL trainer + PEFT only; no custom trainer, optimizer or sampler.
Internal callbacks are cooperative guards, NOT a platform allocation watchdog.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import sys
import time
from pathlib import Path

from .probe import (
    CONFIG,
    Records,
    admission_errors,
    check_deadline,
    load_bank,
    messages,
    saturated,
    validate_cpu,
)


def verify_snapshot(snapshot, manifest_path):
    manifest = json.loads(Path(manifest_path).read_text())
    if manifest["checkpoint"] != CONFIG["checkpoint"] or manifest["revision"] != CONFIG["revision"]:
        raise ValueError("Wrong checkpoint provenance")
    needed = {"config.json", "tokenizer.json", "tokenizer_config.json"}
    needed |= {
        str(p.relative_to(snapshot))
        for p in snapshot.rglob("*")
        if p.is_file() and p.suffix in (".json", ".txt", ".model", ".jinja")
    }
    weights = {p.name for p in snapshot.glob("*.safetensors")}
    needed |= weights
    if not weights or not needed <= set(manifest["sha256"]):
        raise ValueError("Incomplete snapshot/manifest")
    for name, expected in manifest["sha256"].items():
        path = (snapshot / name).resolve()
        if not path.is_relative_to(snapshot.resolve()):
            raise ValueError("Manifest path escapes snapshot")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != expected:
            raise ValueError(f"Checkpoint hash mismatch: {name}")


def execute(admission, snapshot, output, telemetry):
    errors = admission_errors(admission, time.time())
    if errors:
        raise RuntimeError(f"Execution BLOCKED: {errors}")
    validate_cpu()
    if sys.version_info[:2] != (3, 11) or int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise RuntimeError("Candidate requires Python 3.11 and one training process")
    for name, expected in CONFIG["packages"].items():
        if importlib.metadata.version(name).split("+")[0] != expected:
            raise RuntimeError(f"Unverified package version: {name}")
    check_deadline(admission, time.time())
    verify_snapshot(snapshot, admission["checkpoint_hash_manifest"])
    os.environ.update(
        HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1", WANDB_DISABLED="true"
    )
    # Deliberately lazy: these imports must never run during CPU preparation/tests.
    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model, get_peft_model_state_dict
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        GenerationConfig,
        TrainerCallback,
        set_seed,
    )
    from trl import GRPOConfig, GRPOTrainer

    if torch.version.cuda != CONFIG["torch_cuda"] or not torch.cuda.is_available():
        raise RuntimeError("Unverified CUDA runtime")
    if torch.cuda.device_count() != 1:
        raise RuntimeError(
            "Expose exactly one T4 to this single-process runner; count all allocated cards externally"
        )
    if torch.cuda.get_device_capability(0) != (7, 5):
        raise RuntimeError("Candidate is scoped to a T4")
    output.mkdir()  # Never overwrite a prior run.
    items = load_bank()
    records = Records(items)
    updates = 0
    losses = []
    gradient_checks = []
    train_batches = []
    trainer = None

    def guard():
        check_deadline(admission, time.time())
        if torch.cuda.max_memory_reserved() / 2**30 > 12.5:
            raise RuntimeError("Reserved allocator memory above 12.5 GiB")

    def persist(status, **extra):
        (output / "probe.json").write_text(
            json.dumps(
                {
                    "status": status,
                    "updates": updates,
                    "rows": records.rows,
                    "groups": records.groups,
                    "losses": losses,
                    "gradient_checks": gradient_checks,
                    **extra,
                },
                indent=2,
                allow_nan=False,
            )
            + "\n"
        )

    class Checks(TrainerCallback):
        def on_step_begin(self, args, state, control, **kwargs):
            guard()
            if updates >= 2:
                raise RuntimeError("Optimizer update cap")

        def on_substep_end(self, args, state, control, **kwargs):
            guard()

        def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
            guard()
            grads = [p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
            if not grads or not all(torch.isfinite(g).all().item() for g in grads):
                raise RuntimeError("Missing/nonfinite gradients")
            gradient_checks.append(True)

        def on_optimizer_step(self, args, state, control, **kwargs):
            nonlocal updates
            if trainer.accelerator.optimizer_step_was_skipped:
                raise RuntimeError("FP16 optimizer step skipped")
            updates += 1
            guard()

        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs and "loss" in logs:
                loss = float(logs["loss"])
                if not torch.isfinite(torch.tensor(loss)).item():
                    raise RuntimeError("Nonfinite loss")
                losses.append(loss)

    try:
        guard()
        set_seed(CONFIG["trainer"]["seed"])
        tokenizer = AutoTokenizer.from_pretrained(
            snapshot, local_files_only=True, trust_remote_code=False, padding_side="left"
        )
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token = tokenizer.eos_token
        if type(tokenizer.eos_token_id) is not int:
            raise RuntimeError("Expected one native EOS token")
        rendered = {
            x["id"]: tokenizer.apply_chat_template(
                messages(x), tokenize=False, add_generation_prompt=True
            )
            for x in items
        }
        lengths = {
            key: len(tokenizer(text, add_special_tokens=False)["input_ids"])
            for key, text in rendered.items()
        }
        if max(lengths.values()) > 1024:
            raise RuntimeError("Native prompt exceeds cap; no truncation/repair")
        guard()
        base = AutoModelForCausalLM.from_pretrained(
            snapshot,
            local_files_only=True,
            trust_remote_code=False,
            torch_dtype=torch.float16,
            use_safetensors=True,
            attn_implementation="sdpa",
        ).to("cuda")
        base.config.use_cache = False
        model = get_peft_model(base, LoraConfig(**CONFIG["lora"]))
        trainable = {name: p for name, p in model.named_parameters() if p.requires_grad}
        if not trainable or any(p.dtype != torch.float32 for p in trainable.values()):
            raise RuntimeError("Expected FP32 adapters with FP16 frozen base")
        before = {name: p.detach().cpu().clone() for name, p in trainable.items()}
        if not all(torch.isfinite(p).all().item() for p in model.parameters()):
            raise RuntimeError("Nonfinite checkpoint/adapter")
        data = [
            {"prompt": rendered[x["id"]], "probe_id": x["id"]}
            for x in items
            if x["stage"] == "train"
        ]

        def reward(completions, completion_ids, probe_id, **kwargs):
            guard()
            index = len(train_batches)
            expected = [x["probe_id"] for x in data[index * 4 : index * 4 + 4] for _ in range(4)]
            if index >= 2 or probe_id != expected:
                raise RuntimeError("Unexpected trainer grouping/order/resampling")
            values, groups = records.add(
                probe_id, completions, completion_ids, tokenizer.eos_token_id, "train"
            )
            train_batches.append(groups)
            persist("RUNNING")
            if saturated(train_batches):
                raise RuntimeError(
                    "Two successive >90% zero-variance training batches; stop, do not resample"
                )
            return values

        args = GRPOConfig(output_dir=str(output / "trainer"), **CONFIG["trainer"])
        trainer = GRPOTrainer(
            model=model,
            args=args,
            reward_funcs=reward,
            train_dataset=Dataset.from_list(data),
            processing_class=tokenizer,
            callbacks=[Checks()],
        )
        if trainer.ref_model is not None or trainer.accelerator.num_processes != 1:
            raise RuntimeError("Reference sharing / single-process assumptions failed")
        guard()
        model.eval()
        set_seed(CONFIG["diagnostic_seed"])
        gen = GenerationConfig(
            max_new_tokens=192,
            do_sample=True,
            temperature=1.0,
            top_p=1.0,
            top_k=0,
            repetition_penalty=1.0,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
            bos_token_id=tokenizer.bos_token_id,
        )
        for item in [x for x in items if x["stage"] == "diagnostic"]:
            guard()
            encoded = tokenizer(
                [rendered[item["id"]]] * 4, return_tensors="pt", add_special_tokens=False
            ).to("cuda")
            with torch.inference_mode():
                generated = model.generate(**encoded, generation_config=gen)
            tokens = generated[:, encoded["input_ids"].shape[1] :].tolist()
            tokens = [
                row[: row.index(tokenizer.eos_token_id) + 1]
                if tokenizer.eos_token_id in row
                else row
                for row in tokens
            ]
            texts = tokenizer.batch_decode(tokens, skip_special_tokens=True)
            records.add([item["id"]] * 4, texts, tokens, tokenizer.eos_token_id, "diagnostic")
            persist("RUNNING")
        set_seed(CONFIG["trainer"]["seed"])
        guard()
        trainer.train()
        guard()
        after = {name: p.detach().cpu() for name, p in trainable.items()}
        changed = any(not torch.equal(before[name], p) for name, p in after.items())
        differences = [after[name].double() - before[name].double() for name in before]
        max_change = max(d.abs().max().item() for d in differences)
        l2_change = sum(d.square().sum().item() for d in differences) ** 0.5
        if not all(torch.isfinite(p).all().item() for p in after.values()):
            raise RuntimeError("Nonfinite adapter")
        adapter = output / "adapter"
        model.save_pretrained(adapter, safe_serialization=True)
        saved = get_peft_model_state_dict(model, adapter_name="default")
        model.load_adapter(adapter, adapter_name="reload", is_trainable=False)
        restored = get_peft_model_state_dict(model, adapter_name="reload")
        reloaded = saved.keys() == restored.keys() and all(
            torch.equal(saved[k], restored[k]) for k in saved
        )
        guard()
        # External sampled NVML includes all allocated cards, unlike allocator stats.
        sampled = json.loads(telemetry.read_text())
        peaks = sampled["peak_gib_per_allocated_device"]
        samples = sampled["samples_per_allocated_device"]
        if (
            sampled["allocation_start_epoch"] != admission["allocation_start_epoch"]
            or not 0 <= time.time() - sampled["last_sample_epoch"] <= 5
        ):
            raise RuntimeError("Stale or wrong-allocation NVML telemetry")
        if (
            len(peaks) != admission["allocated_device_count"]
            or len(samples) != len(peaks)
            or min(samples) < 1
        ):
            raise RuntimeError("Incomplete external NVML telemetry")
        result = records.result(
            updates=updates,
            finite=len(losses) == 2 and len(gradient_checks) == 2,
            changed=changed,
            reloaded=reloaded,
            nvml_peak_gib=max(peaks),
        )
        result["prompt_lengths"] = lengths
        result["allocator_peak_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
        result["adapter_max_abs_change"] = max_change
        result["adapter_l2_change"] = l2_change
        persist("AWAITING_EXTERNAL_RELEASE_AUDIT", result=result)
    except BaseException as exc:
        persist("STOPPED_NOT_ESTABLISHED", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        # Process exit is not proof that Kaggle released the allocation.
        trainer = None
        torch.cuda.empty_cache()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--admission", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--telemetry", type=Path, required=True)
    args = parser.parse_args()
    execute(json.loads(args.admission.read_text()), args.checkpoint, args.output, args.telemetry)


if __name__ == "__main__":
    main()
