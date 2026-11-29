"""Execution/journal/freeze controls for EXP-020; no model generation."""

import json
from pathlib import Path

import pytest

from experiments import exp20_stage1 as run


def test_sampling_settings_preserve_original_contract():
    assert run.SETTINGS["max_new_tokens"] == run.pilot.CAP == 256
    assert run.SETTINGS["temperature"] == 0.8
    assert run.SETTINGS["top_p"] == 0.95
    assert run.SETTINGS["top_k"] == 0
    assert run.BUDGET == 1800
    assert run.runtime()["dtype"] == "float32"


def test_exclusive_artifact_never_overwrites(tmp_path):
    path = tmp_path / "result.json"
    run.save_new(path, {"original": True})
    with pytest.raises(FileExistsError):
        run.save_new(path, {"overwritten": True})
    assert json.loads(path.read_text()) == {"original": True}


def test_checkpoint_verifier_rejects_tampered_file(tmp_path):
    path = tmp_path / "config.json"
    path.write_text("{}")
    manifest = dict(
        files={"config.json": dict(bytes=2, sha256=run.digest(path))},
        runtime=run.runtime(),
        generation=run.SETTINGS,
    )
    run.verify_checkpoint(tmp_path, manifest)
    path.write_text("[]")
    with pytest.raises(ValueError, match="checkpoint mismatch"):
        run.verify_checkpoint(tmp_path, manifest)


def test_deadline_is_a_stopping_exception():
    with pytest.raises(TimeoutError, match="1,800-second"):
        run.deadline(None, None)


def test_rendered_prompts_preserve_fixture_and_non_thinking_mode():
    snapshot = (
        Path.home()
        / ".cache/huggingface/hub/models--HuggingFaceTB--SmolLM3-3B"
        / "snapshots"
        / run.pilot.REVISION
    )
    if not (snapshot / "tokenizer.json").exists():
        pytest.skip("Pinned tokenizer not installed; no downloads permitted")
    _, prompts = run.rendered_prompts(snapshot)
    assert len(prompts) == 24
    assert prompts == run.rendered_prompts(snapshot)[1]
    fixture = json.loads((run.DIRECTORY / "graphs.json").read_text())
    for graph, prompt in zip(fixture, prompts, strict=True):
        assert graph["messages"][0]["content"] in prompt["rendered_prompt"]
        assert "Reasoning Mode: /no_think" in prompt["rendered_prompt"]
        assert "Today Date: 28 November 2026" in prompt["rendered_prompt"]
        assert prompt["rendered_prompt"].endswith("<think>\n\n</think>\n")
        assert prompt["prompt_tokens"] + run.SETTINGS["max_new_tokens"] <= run.CONTEXT


def test_diagnostics_keep_partial_groups_inconclusive():
    fixture = json.loads((run.DIRECTORY / "graphs.json").read_text())
    g = fixture[0]
    row = dict(
        graph=g["id"],
        depth=g["depth"],
        seed=g["seeds"][0],
        reward=0,
        parseable=False,
        stop_reason="limit",
        final_answer_correct=False,
        valid_prefix_length=0,
        failure="malformed",
        prompt_tokens=100,
        generated_tokens=256,
    )
    result = run.diagnostics([row], fixture)
    assert result["status"] == "INCONCLUSIVE"
    assert result["groups"][0]["advantages"] == [0]
    assert result["malformed_fraction"] == result["truncated_fraction"] == 1
    assert result["completed_groups"] == 0
    assert result["difficulty"][0]["completions"] == 1
    assert result["failures"] == {"malformed": 1}
