"""Weight-free CPU qualification of the actual pinned generation-config merge.

Run as a module in an isolated environment with Transformers 4.56.2/Torch 2.8.0.
Only runner config/call AST nodes execute; neither execute() nor library generate()
is called. The model-free receiver delegates resolution to the real library.
"""

import ast
import hashlib
import importlib.metadata
import inspect
import json
import os
import platform
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

from experiments.qwen3_baseline_readiness import run


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def qualify():
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_DATASETS_OFFLINE="1")
    for name, version in {"transformers": "4.56.2", "torch": "2.8.0"}.items():
        if importlib.metadata.version(name).split("+")[0] != version:
            raise RuntimeError(f"Expected {name}=={version}; no version substitution")

    import torch
    from transformers import GenerationConfig, StoppingCriteriaList
    from transformers.generation.utils import GenerationMixin

    if torch.version.cuda is not None:
        raise RuntimeError("Qualification requires a CPU-only Torch build")
    provenance = json.loads((run.HERE / "sampling-correction.json").read_text())
    root = run.HERE.parents[1]
    for path, digest in provenance["candidate_sha256"].items():
        assert sha256(root / path) == digest, f"PR #62 source drift: {path}"
    expected = provenance["effective_settings_spy"]
    metadata = json.loads((run.HERE / "upstream_metadata.json").read_text())["generation_config"]
    outcomes = {}
    with tempfile.TemporaryDirectory(prefix="rlvr-config-only-") as directory:
        snapshot = Path(directory)
        (snapshot / "generation_config.json").write_text(json.dumps(metadata))
        for label in ("old_config_only", "corrected_explicit_kwargs"):
            tree = ast.parse(Path(run.__file__).read_text())
            execute = next(
                n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "execute"
            )
            body = next(n.body for n in execute.body if isinstance(n, ast.Try))
            start = next(
                i
                for i, n in enumerate(body)
                if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "gen" for t in n.targets)
            )
            config_nodes = body[start : start + 3]
            assert isinstance(config_nodes[1], ast.If)
            assert ast.unparse(config_nodes[2].value.func) == "gen.update"
            calls = [
                n
                for n in ast.walk(execute)
                if isinstance(n, ast.Call) and ast.unparse(n.func) == "model.generate"
            ]
            assert len(calls) == 1
            call = calls[0]
            if label == "old_config_only":
                call.keywords = [k for k in call.keywords if k.arg not in ("temperature", "top_p")]
            native = GenerationConfig.from_pretrained(snapshot, local_files_only=True)
            receiver = SimpleNamespace(generation_config=native)
            encoded = {"input_ids": object(), "attention_mask": object()}
            stopping = object()

            def resolve(
                *,
                generation_config,
                stopping_criteria,
                _receiver=receiver,
                _encoded=encoded,
                _stopping=stopping,
                **kwargs,
            ):
                assert stopping_criteria == [_stopping]
                explicit = {k: v for k, v in kwargs.items() if k not in _encoded}
                # No copied merge rules, model construction, forward, or generate.
                effective, unused = GenerationMixin._prepare_generation_config(
                    _receiver, generation_config, **kwargs
                )
                assert unused.keys() == _encoded.keys()
                assert all(unused[k] is v for k, v in _encoded.items())
                return {
                    "explicit_kwargs": explicit,
                    "effective": {k: getattr(effective, k) for k in expected},
                }

            receiver.generate = resolve  # Intercept the runner call; never library generate().
            namespace = dict(
                GenerationConfig=GenerationConfig,
                args=SimpleNamespace(snapshot=snapshot),
                model=receiver,
                encoded=encoded,
                stopping=stopping,
                StoppingCriteriaList=StoppingCriteriaList,
            )
            exec(
                compile(ast.Module(body=config_nodes, type_ignores=[]), "runner-config", "exec"),
                namespace,
            )
            outcomes[label] = eval(compile(ast.Expression(call), "runner-call", "eval"), namespace)
    assert outcomes["old_config_only"]["explicit_kwargs"] == {}
    assert outcomes["old_config_only"]["effective"] == expected | {"temperature": 0.7, "top_p": 0.8}
    assert outcomes["corrected_explicit_kwargs"]["explicit_kwargs"] == {
        "temperature": 1.0,
        "top_p": 1.0,
    }
    assert outcomes["corrected_explicit_kwargs"]["effective"] == expected
    method_file = inspect.getfile(GenerationMixin._prepare_generation_config)
    return {
        "issue": 64,
        "library_qualification": "GO",
        "execution_readiness": "BLOCKED: new authorization, submitted-source identity and current shared free GPU admission required",
        "environment": {
            "python": sys.version,
            "executable": sys.executable,
            "platform": platform.platform(),
            "torch_cuda_build": torch.version.cuda,
        },
        "packages": {
            d.metadata["Name"]: d.version
            for d in sorted(
                importlib.metadata.distributions(), key=lambda d: d.metadata["Name"].lower()
            )
        },
        "sha256": {
            "runner": sha256(run.__file__),
            "native_metadata": sha256(run.HERE / "upstream_metadata.json"),
            "check": sha256(__file__),
            "installed_generation_utils": sha256(method_file),
        },
        "merge_method": "transformers.generation.utils.GenerationMixin._prepare_generation_config",
        "outcomes": outcomes,
        "scope": "Real pinned-library CPU config integration only; no model/tokenizer construction, weights, inference, training, GPU access or hosted execution",
    }


if __name__ == "__main__":
    print(json.dumps(qualify(), indent=2, allow_nan=False))
