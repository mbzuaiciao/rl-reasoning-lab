"""EXP-020B: one cache-corrected preflight, then at most one production run.

All EXP-020 files remain unchanged. Reuse its exact sampler/scorer/runtime;
only pass explicit generation cache controls and use separate output paths.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import resource
import signal
import subprocess
from pathlib import Path
from time import monotonic

if __package__:
    from . import exp20_stage1 as old
else:
    import exp20_stage1 as old

ROOT = old.pilot.ROOT
DIRECTORY = ROOT / "experiments/exp20b"
SMOKE_SECONDS = 300
CACHE_KWARGS = dict(use_model_defaults=False, use_cache=True)


def frozen(committed=False):
    old.verify_freeze()
    manifest = json.loads((DIRECTORY / "freeze.json").read_text())
    for name, expected in manifest.items():
        path = ROOT / name
        if old.digest(path) != expected:
            raise ValueError(f"Frozen EXP-020B mismatch: {name}")
        if (
            committed
            and subprocess.check_output(["git", "show", f"HEAD:{name}"], cwd=ROOT)
            != path.read_bytes()
        ):
            raise ValueError(f"Uncommitted frozen file: {name}")
    if committed:
        name = "experiments/exp20b/freeze.json"
        if (
            subprocess.check_output(["git", "show", f"HEAD:{name}"], cwd=ROOT)
            != (ROOT / name).read_bytes()
        ):
            raise ValueError("Uncommitted EXP-020B freeze manifest")
    return manifest


class CachedModel:
    """Minimal production correction; leave the historical sampler intact."""

    def __init__(self, model):
        self.model = model
        self.resolved = None

    def generate(self, *args, **kwargs):
        config = kwargs["generation_config"]
        resolved, _ = self.model._prepare_generation_config(config, **CACHE_KWARGS)
        if resolved.to_dict() != config.to_dict() or resolved.use_cache is not True:
            raise ValueError("Effective generation configuration differs from explicit request")
        self.resolved = resolved.to_dict()
        return self.model.generate(*args, **kwargs, **CACHE_KWARGS)


def cache_proven(trace, prompt_tokens, layers):
    if len(trace) < 2:
        return False
    first = trace[0]
    for i, turn in enumerate(trace):
        after = prompt_tokens + i
        if (
            turn["input_tokens"] != (prompt_tokens if i == 0 else 1)
            or turn["use_cache"] is not True
            or turn["after"] != after
            or turn["layer_lengths"] != [after] * layers
            or turn["key_prefix"] != first["key_prefix"]
            or turn["value_prefix"] != first["value_prefix"]
        ):
            return False
        if i and (
            turn["before"] != after - 1 or turn["cache_before"] != trace[i - 1]["cache_after"]
        ):
            return False
    return True


def projection(rows, load_seconds):
    """Conservative upper-cap workload, plus observed prefill and overhead."""
    if len(rows) != 3 or any(not row["cache_proven"] for row in rows):
        return None
    prefill = max(r["trace"][0]["seconds"] for r in rows)
    # Include sampling/hook overhead; subtract only the measured first forward.
    decode = max(
        (r["elapsed_seconds"] - r["trace"][0]["seconds"]) / (r["generated_tokens"] - 1)
        for r in rows
    )
    return dict(
        prefill_seconds=prefill,
        decode_seconds_per_token=decode,
        full_cap_tokens=192 * 256,
        safety_multiplier=1.25,
        fixed_overhead_seconds=60,
        full_cap_seconds=load_seconds + 60 + 1.25 * (192 * prefill + 192 * 256 * decode),
        # Context only: 7x64 + 1x256 tokens in each eight-draw group.
        mixed_length_seconds=load_seconds
        + 60
        + 1.25 * (192 * prefill + 24 * (7 * 64 + 256) * decode),
    )


def smoke(snapshot):
    identity = frozen(committed=True)
    manifest = json.loads((old.DIRECTORY / "model_manifest.json").read_text())
    old.verify_checkpoint(snapshot, manifest)
    fixture = json.loads((DIRECTORY / "smoke_fixture.json").read_text())
    output = ROOT / "experiments/results/exp20b_preflight.json"
    old.save_new(
        DIRECTORY / "preflight_attempt.json",
        dict(
            source_commit=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True, cwd=ROOT
            ).strip()
        ),
    )
    report = dict(
        experiment="EXP-020B",
        status="BLOCKED",
        reason="Preflight incomplete",
        frozen=identity,
        runtime=old.runtime(),
        cache_kwargs=CACHE_KWARGS,
        smoke_budget_seconds=SMOKE_SECONDS,
        rows=[],
        active_slot=None,
        active_trace=[],
        attempted_completions=0,
        production_completions=0,
        training_steps=0,
    )
    started = monotonic()

    def deadline(_signum, _frame):
        raise TimeoutError("EXP-020B 300-second smoke deadline reached")

    previous = signal.signal(signal.SIGALRM, deadline)
    with output.open("x") as handle, output.with_suffix(".jsonl").open("x") as journal:
        signal.alarm(SMOKE_SECONDS)
        try:
            torch = old.setup()
            loading = monotonic()
            model, info = old.load_model(snapshot, torch)
            report["load_seconds"] = monotonic() - loading
            report["loading_info"] = info
            report["model_layers"] = model.config.num_hidden_layers
            from transformers import AutoTokenizer, GenerationConfig

            tokenizer = AutoTokenizer.from_pretrained(
                snapshot, local_files_only=True, trust_remote_code=False
            )
            if (
                tokenizer.encode(fixture["rendered_prompt"], add_special_tokens=False)
                != fixture["input_ids"]
            ):
                raise ValueError("Smoke tokenization mismatch")
            ids = torch.tensor([fixture["input_ids"]], dtype=torch.long)
            cached = CachedModel(model)
            timing = {}

            def before(_model, _args, kwargs):
                past = kwargs.get("past_key_values")
                timing.update(
                    start=monotonic(),
                    input_tokens=kwargs["input_ids"].shape[-1],
                    use_cache=kwargs.get("use_cache"),
                    before=past.get_seq_length() if past is not None else 0,
                    cache_before=id(past) if past is not None else None,
                )

            def after(_model, _args, _kwargs, result):
                past = result.past_key_values
                if past is None:
                    raise ValueError("SmolLM3 did not return a cache")

                def prefix_hash(tensor):
                    return hashlib.sha256(
                        tensor[0, 0, 0, :8].detach().numpy().tobytes()
                    ).hexdigest()

                report["active_trace"].append(
                    dict(
                        **{k: v for k, v in timing.items() if k != "start"},
                        seconds=monotonic() - timing["start"],
                        after=past.get_seq_length(),
                        cache_after=id(past),
                        layer_lengths=[
                            past.get_seq_length(i) for i in range(model.config.num_hidden_layers)
                        ],
                        key_prefix=prefix_hash(past.layers[0].keys),
                        value_prefix=prefix_hash(past.layers[0].values),
                    )
                )

            pre = model.register_forward_pre_hook(before, with_kwargs=True)
            post = model.register_forward_hook(after, with_kwargs=True)
            try:
                for slot in fixture["slots"]:
                    report["active_slot"] = slot
                    report["active_trace"] = []
                    report["attempted_completions"] += 1
                    torch.manual_seed(slot["seed"])
                    config = GenerationConfig(
                        **dict(old.SETTINGS, max_new_tokens=slot["cap"], min_new_tokens=slot["cap"])
                    )
                    began = monotonic()
                    with torch.inference_mode():
                        tokens = cached.generate(
                            ids, attention_mask=torch.ones_like(ids), generation_config=config
                        )[0, ids.shape[1] :].tolist()
                    trace = report["active_trace"]
                    row = dict(
                        **slot,
                        generated_tokens=len(tokens),
                        token_ids=tokens,
                        completion=tokenizer.decode(
                            tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False
                        ),
                        elapsed_seconds=monotonic() - began,
                        trace=trace,
                        cache_proven=cache_proven(
                            trace, ids.shape[1], model.config.num_hidden_layers
                        ),
                        resolved_generation=cached.resolved,
                    )
                    report["rows"].append(row)
                    report["active_slot"], report["active_trace"] = None, []
                    journal.write(json.dumps(row) + "\n")
                    journal.flush()
                    os.fsync(journal.fileno())
                    print(
                        f"Smoke {slot['cap']} tokens: {row['elapsed_seconds']:.3f}s; cache={row['cache_proven']}",
                        flush=True,
                    )
                    if len(tokens) != slot["cap"] or not row["cache_proven"]:
                        raise ValueError("Smoke length/cache reuse check failed")
            finally:
                pre.remove()
                post.remove()
            report["projection"] = projection(report["rows"], report["load_seconds"])
            supported = (
                report["projection"] is not None
                and report["projection"]["full_cap_seconds"] <= old.BUDGET
            )
            report["status"] = "PASS" if supported else "BLOCKED"
            report["reason"] = (
                "Cache and conservative 192-response projection passed"
                if supported
                else "Cached full-run projection exceeds the frozen 1,800-second budget"
            )
        except (OSError, RuntimeError, ValueError, TimeoutError, KeyboardInterrupt) as exc:
            report["reason"] = f"{type(exc).__name__}: {exc}"
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, previous)
            report["elapsed_seconds"] = monotonic() - started
            report["peak_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            report.setdefault("projection", None)
            json.dump(report, handle, indent=2)
            handle.write("\n")
    print(
        json.dumps({k: report[k] for k in ("status", "reason", "elapsed_seconds", "projection")}),
        flush=True,
    )


def production(snapshot):
    """Same production sampler, unchanged reward gate, separate one-attempt lock."""
    identity = frozen(committed=True)
    preflight_path = ROOT / "experiments/results/exp20b_preflight.json"
    receipt = json.loads(preflight_path.read_text())
    if receipt["status"] != "PASS" or receipt["frozen"] != identity:
        raise ValueError("Production forbidden: EXP-020B preflight did not pass")
    # Preflight results and exact source must be committed before production.
    if (
        subprocess.check_output(
            ["git", "show", f"HEAD:{preflight_path.relative_to(ROOT)}"], cwd=ROOT
        )
        != preflight_path.read_bytes()
    ):
        raise ValueError("Uncommitted preflight receipt")
    old.verify_checkpoint(snapshot, json.loads((old.DIRECTORY / "model_manifest.json").read_text()))
    lock = DIRECTORY / "production_attempt.json"
    old.save_new(
        lock,
        dict(
            source_commit=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
            ).strip()
        ),
    )
    report = dict(
        experiment="EXP-020B",
        frozen=identity,
        rows=[],
        attempted_slots=0,
        active_slot=None,
        training_steps=0,
        stop_reason="interrupted",
        source_commit=json.loads(lock.read_text())["source_commit"],
    )
    fixture = json.loads((old.DIRECTORY / "graphs.json").read_text())
    path = ROOT / "experiments/results/exp20b_production.json"
    started = monotonic()
    previous = signal.signal(signal.SIGALRM, old.deadline)
    with path.open("x") as handle, path.with_suffix(".jsonl").open("x") as journal:
        signal.alarm(old.BUDGET)
        try:
            torch = old.setup()
            model, _ = old.load_model(snapshot, torch)
            tokenizer, prompts = old.rendered_prompts(snapshot)
            if prompts != json.loads((old.DIRECTORY / "rendered_prompts.json").read_text()):
                raise ValueError("Production prompt identity mismatch")
            old.sample(CachedModel(model), tokenizer, torch, fixture, prompts, journal, report)
            report["stop_reason"] = "complete"
        except (OSError, ValueError, RuntimeError, KeyboardInterrupt) as exc:
            report["stop_reason"] = f"{type(exc).__name__}: {exc}"
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, previous)
            report["elapsed_seconds"] = monotonic() - started
            report["summary"] = old.diagnostics(report["rows"], fixture)
            report["status"] = report["summary"]["status"]
            json.dump(report, handle, indent=2)
            handle.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("smoke", "production"))
    parser.add_argument("--snapshot", required=True, type=Path)
    args = parser.parse_args()
    (smoke if args.mode == "smoke" else production)(args.snapshot)


if __name__ == "__main__":
    main()
