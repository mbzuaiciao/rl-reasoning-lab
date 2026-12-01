"""Execute the runner's config construction and generate call with CPU-only spies.

No Transformers installation, model, tensors, tokenizer or inference. The spy
models the relevant 4.56.2 fallback then kwargs precedence; it is not a library
integration test. See docs/qwen3_sampling_correction.md for the source audit.
"""

import ast
import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments.qwen3_baseline_readiness import run

EXPECTED = {
    "do_sample": True,
    "temperature": 1.0,
    "top_p": 1.0,
    "top_k": 0,
    "max_new_tokens": 192,
    "min_p": None,
    "repetition_penalty": 1.0,
    "use_cache": True,
    "bos_token_id": 151643,
    "eos_token_id": [151645, 151643],
    "pad_token_id": 151643,
}


class ConfigSpy(SimpleNamespace):
    def update(self, **kwargs):
        self.__dict__.update(kwargs)


def generation_boundary(source, *, remove_overrides=False):
    """Run actual AST nodes, so a copied test configuration cannot hide regressions."""
    tree = ast.parse(source)
    execute = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "execute")
    body = next(n.body for n in execute.body if isinstance(n, ast.Try))
    start = next(
        i
        for i, n in enumerate(body)
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "gen" for t in n.targets)
    )
    # from_pretrained, native EOS/pad guard, update: all executed unchanged.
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
    if remove_overrides:
        call.keywords = [k for k in call.keywords if k.arg not in ("temperature", "top_p")]

    metadata = json.loads((run.HERE / "upstream_metadata.json").read_text())["generation_config"]
    assert (metadata["temperature"], metadata["top_p"], metadata["top_k"]) == (0.7, 0.8, 20)
    assert metadata["transformers_version"] == "4.51.0"  # Enables >=4.50 fallback.
    # Relevant global defaults in 4.56.2; remaining keys are native model fields.
    defaults = dict(
        do_sample=False,
        temperature=1.0,
        top_p=1.0,
        top_k=50,
        max_new_tokens=None,
        min_p=None,
        repetition_penalty=1.0,
        use_cache=True,
        bos_token_id=None,
        eos_token_id=None,
        pad_token_id=None,
    )
    inherited = defaults | metadata
    seen = {}
    encoded = {"input_ids": object(), "attention_mask": object()}
    stopping = object()
    sentinel = object()

    def from_pretrained(snapshot, **kwargs):
        assert snapshot == "unused-local-snapshot"
        assert kwargs == {"local_files_only": True}
        return ConfigSpy(**copy.deepcopy(inherited))

    def generate(*, generation_config, stopping_criteria, **kwargs):
        assert stopping_criteria == [stopping]
        assert all(kwargs.pop(k) is v for k, v in encoded.items())
        seen["explicit"] = kwargs.copy()
        resolved = copy.deepcopy(vars(generation_config))
        for key, value in inherited.items():
            if key != "transformers_version" and resolved.get(key) == defaults.get(key):
                resolved[key] = value
        resolved.update(kwargs)  # Applied AFTER model-default fallback in 4.56.2.
        seen["effective"] = {k: resolved[k] for k in EXPECTED}
        return sentinel

    namespace = {
        "GenerationConfig": SimpleNamespace(from_pretrained=from_pretrained),
        "args": SimpleNamespace(snapshot="unused-local-snapshot"),
        "model": SimpleNamespace(generate=generate),
        "encoded": encoded,
        "StoppingCriteriaList": list,
        "stopping": stopping,
    }
    exec(
        compile(ast.Module(body=config_nodes, type_ignores=[]), "runner-config", "exec"), namespace
    )
    assert eval(compile(ast.Expression(call), "runner-generate", "eval"), namespace) is sentinel
    return seen


def assert_frozen_boundary(seen):
    assert seen["explicit"].get("temperature") == 1.0
    assert seen["explicit"].get("top_p") == 1.0
    assert seen["effective"] == EXPECTED


def test_real_runner_preserves_frozen_sampling_at_generation_boundary():
    assert_frozen_boundary(generation_boundary(Path(run.__file__).read_text()))


def test_old_config_only_override_is_detected():
    seen = generation_boundary(Path(run.__file__).read_text(), remove_overrides=True)
    assert seen["effective"] == EXPECTED | {"temperature": 0.7, "top_p": 0.8}
    with pytest.raises(AssertionError):
        assert_frozen_boundary(seen)


def test_qualified_candidate_source_digest():
    import hashlib

    qualification = json.loads((run.HERE / "sampling-correction.json").read_text())
    for path, digest in qualification["candidate_sha256"].items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
