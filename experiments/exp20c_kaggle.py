"""EXP-020C's offline-only Kaggle entry point. No launch, upload or training code.

A verified external admission receipt is mandatory. CUDA/dtype are the explicit
changes; the original sampler/scorer and EXP-020B cache adapter remain intact.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import signal
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from time import monotonic

# Set before Torch/CUDA initialization, including imports of reused modules.
os.environ.update(
    HF_HUB_OFFLINE="1",
    TRANSFORMERS_OFFLINE="1",
    TOKENIZERS_PARALLELISM="false",
    CUDA_VISIBLE_DEVICES="0",
    CUBLAS_WORKSPACE_CONFIG=":4096:8",
)

if __package__:
    from . import exp20b_cached as prior
else:
    import exp20b_cached as prior

old = prior.old
ROOT = old.pilot.ROOT
DIRECTORY = ROOT / "experiments/exp20c"
TOTAL_SECONDS = 2700
SMOKE_SECONDS = 300
PRODUCTION_SECONDS = 1800
HEADROOM_BYTES = 2 * 1024**3


def admission(receipt, now=None):
    """Fail closed before CUDA initialization or model loading."""
    now = now or datetime.now(UTC)
    if (
        receipt.get("transfer_approved") is not True
        or receipt.get("checkpoint_attached_verified") is not True
        or receipt.get("allocation_cap_verified") is not True
        or receipt.get("free_gpu_only") is not True
    ):
        raise ValueError(
            "Transfer, attachment, free-resource and total-allocation-cap evidence required"
        )
    if (
        receipt.get("accelerator") != "NvidiaTeslaT4"
        or receipt.get("quota_remaining_seconds", 0) < 5400
    ):
        raise ValueError("Exact T4 access and conservative 90-minute quota reserve required")
    if not 0 < receipt.get("platform_session_timeout_seconds", 0) <= 2400:
        raise ValueError("A verified platform session timeout of at most 2,400 seconds is required")
    start = datetime.fromisoformat(receipt["budget_started_utc"])
    deadline = datetime.fromisoformat(receipt["allocation_deadline_utc"])
    if start.utcoffset() is None or deadline.utcoffset() is None:
        raise ValueError("Admission times must include a timezone")
    if not 0 < (deadline - start).total_seconds() <= TOTAL_SECONDS or now < start:
        raise ValueError("Invalid total allocation window")
    remaining = (deadline - now).total_seconds()
    if remaining < SMOKE_SECONDS + PRODUCTION_SECONDS + 120:
        raise ValueError("Insufficient allocation time for setup, smoke and production")
    return remaining


def verify_sources():
    pins = json.loads((DIRECTORY / "source_freeze.json").read_text())
    for name, expected in pins.items():
        if old.digest(ROOT / name) != expected:
            raise ValueError(f"Frozen source/fixture mismatch: {name}")
    return pins


def verify_weights(snapshot):
    manifest = json.loads((old.DIRECTORY / "model_manifest.json").read_text())
    for name, expected in manifest["files"].items():
        p = snapshot / name
        if p.stat().st_size != expected["bytes"] or old.digest(p) != expected["sha256"]:
            raise ValueError(f"Pinned checkpoint mismatch: {name}")
    return manifest


class CudaCachedModel(prior.CachedModel):
    def generate(self, ids, *, attention_mask, generation_config):
        import torch

        torch.cuda.synchronize(0)
        output = super().generate(
            ids.to("cuda:0"),
            attention_mask=attention_mask.to("cuda:0"),
            generation_config=generation_config,
        )
        torch.cuda.synchronize(0)
        return output


def timed(seconds):
    def stop(_signum, _frame):
        raise TimeoutError("EXP-020C phase/allocation deadline reached")

    signal.signal(signal.SIGALRM, stop)
    signal.setitimer(signal.ITIMER_REAL, max(0.001, seconds))


def run(snapshot, output, receipt):
    allowed = admission(receipt)
    pins = verify_sources()
    # No attempt exists until admission succeeds; do not retry after this point.
    output.mkdir(parents=True, exist_ok=True)
    old.save_new(output / "attempt.json", dict(admission=receipt, source_freeze=pins))
    started = monotonic()
    deadline = started + min(
        allowed,
        (
            datetime.fromisoformat(receipt["allocation_deadline_utc"]) - datetime.now(UTC)
        ).total_seconds(),
    )
    report = dict(
        experiment="EXP-020C",
        status="BLOCKED",
        reason="Setup incomplete",
        rows=[],
        attempted_slots=0,
        active_slot=None,
        training_steps=0,
        smoke=[],
        smoke_attempts=0,
        active_smoke=None,
        source_freeze=pins,
    )
    with (
        (output / "result.json").open("x") as final,
        (output / "production.jsonl").open("x") as journal,
    ):
        try:
            timed(min(SMOKE_SECONDS, deadline - monotonic()))
            manifest = verify_weights(snapshot)
            import torch
            from transformers import AutoModelForCausalLM, GenerationConfig

            if importlib.metadata.version("transformers") != "4.57.6":
                raise ValueError(
                    "Pinned Transformers 4.57.6 required; do not install or silently substitute"
                )
            if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
                raise ValueError("Exactly one visible CUDA device required")
            gpu = torch.cuda.get_device_properties(0)
            if "T4" not in gpu.name:
                raise ValueError("Only the approved T4 GPU is permitted")
            torch.set_num_threads(4)
            torch.set_num_interop_threads(1)
            torch.use_deterministic_algorithms(True)
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False
            torch.manual_seed(200000)
            free, total = torch.cuda.mem_get_info(0)
            if free < manifest["indexed_weight_bytes"] + HEADROOM_BYTES:
                raise ValueError("Insufficient initial GPU memory")
            loading = monotonic()
            model, info = AutoModelForCausalLM.from_pretrained(
                snapshot,
                local_files_only=True,
                trust_remote_code=False,
                use_safetensors=True,
                dtype=torch.float16,
                attn_implementation="sdpa",
                output_loading_info=True,
            )
            if any(
                info.get(k)
                for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
            ):
                raise ValueError("Nonexact checkpoint load")
            model.eval().requires_grad_(False).to("cuda:0")
            if type(model).__name__ != "SmolLM3ForCausalLM" or any(
                p.dtype != torch.float16 or p.device.type != "cuda" for p in model.parameters()
            ):
                raise ValueError("Unexpected model, dtype or device")
            torch.cuda.synchronize(0)
            report["load_seconds"] = monotonic() - loading
            tokenizer, prompts = old.rendered_prompts(snapshot)
            if prompts != json.loads((old.DIRECTORY / "rendered_prompts.json").read_text()):
                raise ValueError("Original rendered prompt identity changed")
            requested = GenerationConfig(**old.SETTINGS)
            resolved, _ = model._prepare_generation_config(requested, **prior.CACHE_KWARGS)
            if resolved.to_dict() != requested.to_dict() or resolved.use_cache is not True:
                raise ValueError("Effective cache configuration mismatch before inference")
            runtime = dict(
                packages={n: importlib.metadata.version(n) for n in old.PACKAGES},
                python=platform.python_version(),
                cuda=torch.version.cuda,
                gpu_name=gpu.name,
                gpu_total_bytes=total,
                gpu_free_before_load_bytes=free,
                gpu_driver_inventory=subprocess.check_output(
                    [
                        "nvidia-smi",
                        "--query-gpu=name,driver_version,memory.total",
                        "--format=csv,noheader",
                    ],
                    text=True,
                    timeout=10,
                ).strip(),
                device="cuda:0",
                visible_devices=1,
                dtype="float16",
                attention="sdpa",
                deterministic_algorithms=True,
                tf32=False,
                threads=4,
                interop_threads=1,
                generation=resolved.to_dict(),
                cache_kwargs=prior.CACHE_KWARGS,
                limits=dict(
                    allocation=TOTAL_SECONDS, smoke=SMOKE_SECONDS, production=PRODUCTION_SECONDS
                ),
            )
            # This measured runtime identity is persisted before any inference.
            old.save_new(output / "runtime_freeze.json", runtime)
            report["runtime"] = runtime
            report["gpu_free_after_load_bytes"] = torch.cuda.mem_get_info(0)[0]
            if report["gpu_free_after_load_bytes"] < HEADROOM_BYTES:
                raise ValueError("Insufficient GPU memory headroom after loading")
            cached = CudaCachedModel(model)
            fixture = json.loads((prior.DIRECTORY / "smoke_fixture.json").read_text())
            trace, before_state = [], {}

            def before(_m, _args, kw):
                torch.cuda.synchronize(0)
                past = kw.get("past_key_values")
                before_state.update(
                    start=monotonic(),
                    input_tokens=kw["input_ids"].shape[-1],
                    use_cache=kw.get("use_cache"),
                    before=past.get_seq_length() if past is not None else 0,
                    cache_before=id(past) if past is not None else None,
                )

            def after(_m, _args, _kw, result):
                torch.cuda.synchronize(0)
                if not bool(torch.isfinite(result.logits).all()):
                    raise ValueError("Nonfinite smoke logits")
                past = result.past_key_values
                if past is None:
                    raise ValueError("Missing incremental cache")

                def fingerprint(tensor):
                    return hashlib.sha256(
                        tensor[0, 0, 0, :8].detach().cpu().numpy().tobytes()
                    ).hexdigest()

                trace.append(
                    dict(
                        **{k: v for k, v in before_state.items() if k != "start"},
                        seconds=monotonic() - before_state["start"],
                        after=past.get_seq_length(),
                        cache_after=id(past),
                        layer_lengths=[past.get_seq_length(i) for i in range(36)],
                        key_prefix=fingerprint(past.layers[0].keys),
                        value_prefix=fingerprint(past.layers[0].values),
                    )
                )

            pre = model.register_forward_pre_hook(before, with_kwargs=True)
            post = model.register_forward_hook(after, with_kwargs=True)
            smoke_started = monotonic()
            timed(min(SMOKE_SECONDS - (monotonic() - started), deadline - monotonic()))
            try:
                for i, slot in enumerate(fixture["slots"]):
                    seed, cap = 310001 + i, slot["cap"]
                    report["smoke_attempts"] += 1
                    report["active_smoke"] = dict(seed=seed, trace=trace)
                    trace.clear()
                    torch.manual_seed(seed)
                    ids = torch.tensor([fixture["input_ids"]], dtype=torch.long)
                    began = monotonic()
                    with torch.inference_mode():
                        tokens = cached.generate(
                            ids,
                            attention_mask=torch.ones_like(ids),
                            generation_config=GenerationConfig(
                                **dict(old.SETTINGS, max_new_tokens=cap, min_new_tokens=cap)
                            ),
                        )[0, ids.shape[1] :].tolist()
                    row = dict(
                        seed=seed,
                        cap=cap,
                        token_ids=tokens,
                        generated_tokens=len(tokens),
                        completion=tokenizer.decode(
                            tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False
                        ),
                        elapsed_seconds=monotonic() - began,
                        trace=list(trace),
                        cache_proven=prior.cache_proven(trace, 233, 36),
                        finite_logits=True,
                        resolved_generation=cached.resolved,
                        gpu_free_bytes=torch.cuda.mem_get_info(0)[0],
                        gpu_peak_allocated_bytes=torch.cuda.max_memory_allocated(0),
                        gpu_peak_reserved_bytes=torch.cuda.max_memory_reserved(0),
                    )
                    report["smoke"].append(row)
                    old.save_new(output / f"smoke-{i + 1}.json", row)
                    report["active_smoke"] = None
                    if (
                        len(tokens) != cap
                        or not row["cache_proven"]
                        or torch.cuda.mem_get_info(0)[0] < HEADROOM_BYTES
                    ):
                        raise ValueError("Smoke length/cache/memory gate failed")
            finally:
                pre.remove()
                post.remove()
            report["smoke_seconds"] = monotonic() - started
            report["smoke_inference_seconds"] = monotonic() - smoke_started
            report["projection"] = prior.projection(report["smoke"], report["load_seconds"])
            if (
                report["projection"] is None
                or report["projection"]["full_cap_seconds"] > PRODUCTION_SECONDS
            ):
                raise ValueError("Conservative projection exceeds 1,800 seconds")
            if deadline - monotonic() < PRODUCTION_SECONDS + 60:
                raise ValueError("Insufficient total allocation time before production")
            old.save_new(
                output / "preflight.json",
                dict(status="PASS", projection=report["projection"], runtime=runtime),
            )
            timed(min(PRODUCTION_SECONDS, deadline - monotonic()))
            report["status"] = "INCONCLUSIVE"
            report["reason"] = "Production interrupted"
            production_started = monotonic()
            graphs = json.loads((old.DIRECTORY / "graphs.json").read_text())
            old.sample(cached, tokenizer, torch, graphs, prompts, journal, report)
            report["production_seconds"] = monotonic() - production_started
            report["status"] = old.diagnostics(report["rows"], graphs)["status"]
            report["reason"] = "Single bounded production pass complete"
        except (OSError, ValueError, RuntimeError, KeyboardInterrupt) as exc:
            report["reason"] = f"{type(exc).__name__}: {exc}"
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            report["elapsed_seconds"] = monotonic() - started
            graphs = json.loads((old.DIRECTORY / "graphs.json").read_text())
            report["summary"] = old.diagnostics(report["rows"], graphs)
            if report["status"] == "BLOCKED":
                report["summary"]["status"] = "BLOCKED"
            json.dump(report, final, indent=2)
            final.write("\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--snapshot", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--admission", type=Path, required=True)
    args = p.parse_args()
    run(args.snapshot, args.output, json.loads(args.admission.read_text()))


if __name__ == "__main__":
    main()
