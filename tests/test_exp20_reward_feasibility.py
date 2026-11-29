"""EXP-020 strict reward, oracle and group-gate controls; no model inference."""

import json
from dataclasses import replace

import pytest

from experiments import exp20_reward_feasibility as pilot


@pytest.fixture(scope="module")
def fixture():
    return json.loads((pilot.DIRECTORY / "graphs.json").read_text())


def test_fixture_oracles_and_historical_separation(fixture):
    assert pilot.check_fixture(fixture)["oracle_valid"] == 24
    historical = pilot.historical_identities()
    assert all(tuple(row["example"]["path"]) not in historical for row in fixture)
    assert len({s for row in fixture for s in row["seeds"]}) == 192


def test_strict_reward_controls(fixture):
    ex = pilot.example(fixture[0])
    a, b, c = ex.path
    good = f"R: {a}->{b}; {b}->{c}\nA: {c}"
    assert pilot.evaluate(good, ex)["reward"] == 1
    assert pilot.evaluate(good, ex)["parsed_path"] == [a, b, c]
    for text in (
        f"A: {c}",
        good + f"\nA: {c}",
        good.replace(";", "; junk;"),
        good.replace(f"{b}->{c}", f"{a}->{c}"),
        f"R: {b}->{c}\nA: {c}",
        f"R: {a}->{b}\nA: {c}",
        good.replace(f"A: {c}", f"A: {b}"),
        f"R: {a}->{b}; {a}->{b}; {b}->{c}\nA: {c}",
    ):
        assert pilot.evaluate(text, ex)["reward"] == 0
    partial = pilot.evaluate(f"R: {a}->{b}\nA: {b}", ex)
    assert partial["parseable"] and partial["valid_prefix_length"] == 1
    assert partial["failure"] == "incomplete_path"
    # Complete legal detours earn outcome credit too: no shortest-path exact match.
    spare = next(n for n in "ABCDEFGHIJKLMNOPQRSTUVWXYZ" if n not in ex.path)
    alternate = replace(ex, distractor_edges=[(a, spare), (spare, b)])
    assert (
        pilot.evaluate(f"R: {a}->{spare}; {spare}->{b}; {b}->{c}\nA: {c}", alternate)["reward"] == 1
    )


def test_population_statistics():
    stats = pilot.group_statistics([0] * 4 + [1] * 4)
    assert stats["variance"] == 0.25
    assert stats["advantages"] == pytest.approx([-1] * 4 + [1] * 4)
    for constant in (0, 1):
        assert pilot.group_statistics([constant] * 8)["advantages"] == [0] * 8
    with pytest.raises(ValueError):
        pilot.group_statistics([2])


def rows_for(fixture, mixed):
    return [
        dict(
            graph=g["id"],
            seed=seed,
            reward=int(i in mixed and s == 0),
            parseable=True,
            stop_reason="eos",
        )
        for i, g in enumerate(fixture)
        for s, seed in enumerate(g["seeds"])
    ]


def test_gate_boundaries_and_partial_runs(fixture):
    passing = rows_for(fixture, {0, 1, 2, 3, 8, 9, 16, 17})
    assert pilot.summarize(passing, fixture)["status"] == "GO"
    assert pilot.summarize(passing[:-1], fixture)["status"] == "INCONCLUSIVE"
    assert (
        pilot.summarize(rows_for(fixture, {0, 1, 2, 8, 9, 10, 16, 17}), fixture)["status"]
        == "NO-GO"
    )
    assert pilot.summarize(rows_for(fixture, set(range(7))), fixture)["status"] == "NO-GO"
    for row in passing[:48]:
        row["parseable"] = False
    assert pilot.summarize(passing, fixture)["status"] == "GO"
    passing[48]["parseable"] = False
    assert pilot.summarize(passing, fixture)["status"] == "NO-GO"
    with pytest.raises(ValueError):
        pilot.summarize(passing + passing[:1], fixture)
    with pytest.raises(ValueError):
        pilot.summarize(passing[::-1], fixture)
    empty = pilot.summarize([], fixture)
    assert empty["mixed_groups"] is None and empty["success_fraction"] is None
    assert all(b["mixed_groups"] is None for b in empty["difficulty"])


def test_inventory_detects_missing_shard(tmp_path):
    snap = tmp_path / ".cache/huggingface/hub/models--test--model/snapshots/rev"
    snap.mkdir(parents=True)
    (snap / "config.json").write_text('{"architectures": ["SmolLM3ForCausalLM"]}')
    (snap / "model.safetensors.index.json").write_text(
        '{"weight_map": {"a": "one.safetensors", "b": "two.safetensors"}}'
    )
    (snap / "two.safetensors").write_bytes(b"test")
    (row,) = pilot.inventory(tmp_path)
    assert row["present"] == ["two.safetensors"]
    assert row["missing"] == ["one.safetensors"]


def test_committed_blocked_endpoint(fixture):
    pilot.verify_freeze()
    result = json.loads(
        (pilot.ROOT / "experiments/results/exp20_reward_feasibility.json").read_text()
    )
    assert result["status"] == result["summary"]["status"] == "BLOCKED"
    assert result["rows"] == [] and result["selected_model"] is None
    assert result["inference_calls"] == result["training_steps"] == 0
    assert result["fixture_checks"] == pilot.check_fixture(fixture)
