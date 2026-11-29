"""Audit the saved Stage 1 run; token replay only, never model inference."""

import json

import pytest

from experiments import exp20_stage1 as run

RESULT = run.pilot.ROOT / "experiments/results/exp20_stage1.json"


@pytest.fixture(scope="module")
def report():
    if not RESULT.is_file() or not RESULT.stat().st_size:
        pytest.skip("Stage 1 results not present")
    return json.loads(RESULT.read_text())


def test_saved_stage1_replays_without_generation(report):
    check = run.replay(RESULT)
    assert check["status"] == "PASS"
    assert check["inference_calls"] == 0
    assert check["rows"] == len(report["rows"])


def test_single_attempt_and_generation_caps(report):
    fixture = json.loads((run.DIRECTORY / "graphs.json").read_text())
    expected = [(g["id"], seed) for g in fixture for seed in g["seeds"]]
    rows = report["rows"]
    assert [(r["graph"], r["seed"]) for r in rows] == expected[: len(rows)]
    assert len(rows) <= report["attempted_slots"] <= min(len(rows) + 1, 192)
    assert report["training_steps"] == 0
    assert all(0 < r["generated_tokens"] <= 256 for r in rows)
    assert all(r["stop_reason"] == "eos" or r["generated_tokens"] == 256 for r in rows)
    attempt = json.loads((run.DIRECTORY / "sampling_attempt.json").read_text())
    assert report["source_commit"] == attempt["source_commit"]
    if report["active_slot"]:
        assert (report["active_slot"]["graph"], report["active_slot"]["seed"]) == expected[
            len(rows)
        ]
    if report["summary"]["completed_groups"] < 24:
        assert report["status"] == "INCONCLUSIVE"


def test_resolved_cache_deviation_is_preserved(report):
    resolution = json.loads((run.DIRECTORY / "runtime_resolution.json").read_text())
    assert resolution["changes"] == {"use_cache": {"requested": True, "resolved": False}}
    assert resolution["resolved"]["temperature"] == 0.8
    assert resolution["resolved"]["top_p"] == 0.95
    assert resolution["resolved"]["max_new_tokens"] == 256
    assert resolution["inference_calls"] == 0


def test_raw_artifact_still_matches_original_blocked_preflight(report):
    original = run.DIRECTORY / "freeze.json"
    run.pilot.verify_freeze()
    frozen = json.loads((run.DIRECTORY / "stage1_freeze.json").read_text())
    assert run.digest(original) == frozen["experiments/exp20/freeze.json"]
    assert (
        run.digest(run.pilot.ROOT / "experiments/results/exp20_reward_feasibility.json")
        == frozen["experiments/results/exp20_reward_feasibility.json"]
    )
