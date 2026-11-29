"""Audit only saved EXP-020B smoke evidence; never load model weights."""

import json
from pathlib import Path

import pytest

from experiments import exp20b_cached as run


@pytest.fixture(scope="module")
def receipt():
    path = run.ROOT / "experiments/results/exp20b_preflight.json"
    if not path.exists() or not path.stat().st_size:
        pytest.skip("EXP-020B preflight has not finished")
    return json.loads(path.read_text())


def test_smoke_cache_and_projection_recompute(receipt):
    fixture = json.loads((run.DIRECTORY / "smoke_fixture.json").read_text())
    for row, slot in zip(receipt["rows"], fixture["slots"], strict=False):
        assert (row["seed"], row["cap"]) == (slot["seed"], slot["cap"])
        assert row["generated_tokens"] == len(row["token_ids"]) == slot["cap"]
        assert row["cache_proven"] == run.cache_proven(row["trace"], 233, 36)
        assert row["resolved_generation"]["use_cache"] is True
        assert row["resolved_generation"]["min_new_tokens"] == slot["cap"]
        assert row["resolved_generation"]["temperature"] == run.old.SETTINGS["temperature"]
        assert row["resolved_generation"]["top_p"] == run.old.SETTINGS["top_p"]
    expected = run.projection(receipt["rows"], receipt.get("load_seconds", 0))
    assert receipt["projection"] == expected
    if expected is not None:
        assert (receipt["status"] == "PASS") == (expected["full_cap_seconds"] <= 1800)


def test_smoke_caps_journal_and_no_blocked_production(receipt):
    assert len(receipt["rows"]) <= receipt["attempted_completions"] <= 3
    assert receipt["elapsed_seconds"] <= 305
    assert receipt["training_steps"] == 0
    journal = run.ROOT / "experiments/results/exp20b_preflight.jsonl"
    assert [json.loads(s) for s in journal.read_text().splitlines()] == receipt["rows"]
    if receipt["status"] == "BLOCKED":
        assert not (run.DIRECTORY / "production_attempt.json").exists()
        assert not (run.ROOT / "experiments/results/exp20b_production.json").exists()
        assert receipt["production_completions"] == 0


def test_original_and_corrective_freezes_preserved(receipt):
    assert receipt["frozen"] == run.frozen()
    original = json.loads((run.ROOT / "experiments/results/exp20_stage1.json").read_text())
    assert original["status"] == "INCONCLUSIVE"
    assert len(original["rows"]) == 19
    assert original["summary"]["completed_groups"] == 2


def test_tokenizer_replays_smoke_text_without_generation(receipt):
    from transformers import AutoTokenizer

    snapshot = (
        Path.home()
        / ".cache/huggingface/hub/models--HuggingFaceTB--SmolLM3-3B"
        / "snapshots"
        / run.old.pilot.REVISION
    )
    if not (snapshot / "tokenizer.json").exists():
        pytest.skip("Pinned local tokenizer unavailable; no download permitted")
    tokenizer = AutoTokenizer.from_pretrained(
        snapshot, local_files_only=True, trust_remote_code=False
    )
    for row in receipt["rows"]:
        assert row["completion"] == tokenizer.decode(
            row["token_ids"], skip_special_tokens=True, clean_up_tokenization_spaces=False
        )
