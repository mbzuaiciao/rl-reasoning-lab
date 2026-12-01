"""CPU config/tokenizer and tensor checks only; no model construction or inference."""

import argparse
import hashlib
import importlib.metadata
import json
import resource
import sys
from pathlib import Path


def check(snapshot, weights):
    import torch
    from safetensors import safe_open
    from transformers import AutoConfig, AutoTokenizer, GenerationConfig
    from transformers.models.qwen3.modeling_qwen3 import Qwen3ForCausalLM

    from experiments.outcome_probe.probe import validate_cpu

    if torch.cuda.is_available() or torch.cuda.device_count():
        raise RuntimeError("CPU check refuses CUDA")
    expected = {"torch": "2.8.0", "transformers": "4.56.2", "numpy": "2.2.6", "scipy": "1.16.3"}
    versions = {n: importlib.metadata.version(n).split("+")[0] for n in expected}
    if versions != expected or sys.version_info[:2] != (3, 11):
        raise RuntimeError("Validated environment changed")
    validation = validate_cpu()
    cfg = AutoConfig.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    if cfg.model_type != "qwen3" or cfg.architectures != [Qwen3ForCausalLM.__name__]:
        raise RuntimeError("Unsupported architecture")
    tokenizer = AutoTokenizer.from_pretrained(
        snapshot, local_files_only=True, trust_remote_code=False
    )
    generation = GenerationConfig.from_pretrained(snapshot, local_files_only=True)
    if generation.eos_token_id != [151645, 151643] or tokenizer.eos_token_id != 151645:
        raise RuntimeError("Native EOS changed")
    prompts = json.loads(Path("experiments/outcome_probe/prompts.json").read_text())
    rendered = [
        tokenizer.apply_chat_template(p, tokenize=False, add_generation_prompt=True)
        for p in prompts
    ]
    lengths = [len(tokenizer(t, add_special_tokens=False)["input_ids"]) for t in rendered]
    if len(lengths) != 16 or max(lengths) > 1024:
        raise RuntimeError("Frozen prompt length exceeds cap")
    # Inspect tensor values one tensor at a time; no module/model is instantiated.
    count = 0
    maximum = 0.0
    dtypes = set()
    for path in sorted(weights.glob("*.safetensors")):
        with safe_open(path, framework="pt", device="cpu") as shard:
            for key in shard.keys():
                tensor = shard.get_tensor(key)
                dtypes.add(str(tensor.dtype))
                if not torch.isfinite(tensor).all().item():
                    raise RuntimeError("Nonfinite source tensor")
                cast = tensor.to(torch.float16)
                if not torch.isfinite(cast).all().item():
                    raise RuntimeError("Nonfinite FP16 cast")
                count += tensor.numel()
                maximum = max(maximum, float(tensor.abs().max()))
                del tensor, cast
    return {
        "status": "PASS_CPU_ONLY",
        "python": sys.version,
        "packages": versions,
        "torch_cuda_build": torch.version.cuda,
        "cuda_devices": torch.cuda.device_count(),
        "architecture_import": Qwen3ForCausalLM.__name__,
        "native_prompt_lengths": lengths,
        "rendered_sha256": [hashlib.sha256(t.encode()).hexdigest() for t in rendered],
        "eos_ids": generation.eos_token_id,
        "pad_id": generation.pad_token_id,
        "tensor_values_checked": count,
        "tensor_dtypes": sorted(dtypes),
        "max_absolute_value": maximum,
        "source_and_fp16_cast_finite": True,
        "reference_validation": validation,
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024,
        "model_constructed": False,
        "model_forward_or_generation": False,
        "gpu_memory_fit": "UNMEASURED",
        "gpu_throughput": "UNMEASURED",
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(json.dumps(check(args.snapshot, args.weights), indent=2) + "\n")
