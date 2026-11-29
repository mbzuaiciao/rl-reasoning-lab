"""Focused cache-resolution, trace and preflight stopping controls; no weights."""

import json
from types import SimpleNamespace

import pytest
from transformers import GenerationConfig

from experiments import exp20b_cached as run


def test_explicit_cache_overrides_checkpoint_defaults():
    class Dummy:
        def _prepare_generation_config(self, config, **kwargs):
            assert kwargs == {"use_cache": True, "use_model_defaults": False}
            return config, {}

        def generate(self, *args, **kwargs):
            assert kwargs["use_cache"] is True
            assert kwargs["use_model_defaults"] is False
            return "sentinel"

    config = GenerationConfig(**run.old.SETTINGS)
    adapter = run.CachedModel(Dummy())
    assert adapter.generate(generation_config=config) == "sentinel"
    assert adapter.resolved["use_cache"] is True


def test_cache_resolution_mismatch_stops_before_forward():
    model = SimpleNamespace(
        _prepare_generation_config=lambda *a, **k: (GenerationConfig(use_cache=False), {})
    )
    with pytest.raises(ValueError, match="Effective generation"):
        run.CachedModel(model).generate(generation_config=GenerationConfig(**run.old.SETTINGS))


def trace():
    return [
        dict(
            input_tokens=233 if i == 0 else 1,
            use_cache=True,
            before=0 if i == 0 else 232 + i,
            after=233 + i,
            cache_before=7,
            cache_after=7,
            layer_lengths=[233 + i] * 36,
            key_prefix="key",
            value_prefix="value",
            seconds=0.1,
        )
        for i in range(3)
    ]


def test_actual_cache_reuse_requires_incremental_inputs_and_growth():
    good = trace()
    assert run.cache_proven(good, 233, 36)
    for key, value in (
        ("input_tokens", 234),
        ("before", 0),
        ("cache_before", 8),
        ("layer_lengths", [233] * 36),
        ("key_prefix", "changed"),
        ("use_cache", False),
    ):
        changed = trace()
        changed[1][key] = value
        assert not run.cache_proven(changed, 233, 36)
    assert not run.cache_proven(good[:1], 233, 36)


def test_conservative_projection_and_incomplete_probe_stop():
    rows = [
        dict(
            cache_proven=True,
            trace=[dict(seconds=1)],
            elapsed_seconds=1 + (n - 1) * 0.1,
            generated_tokens=n,
        )
        for n in (8, 64, 256)
    ]
    estimate = run.projection(rows, 5)
    assert estimate["full_cap_seconds"] == pytest.approx(5 + 60 + 1.25 * (192 + 192 * 256 * 0.1))
    assert estimate["full_cap_seconds"] > 1800
    assert run.projection(rows[:2], 5) is None
    rows[1]["cache_proven"] = False
    assert run.projection(rows, 5) is None


def test_smoke_seeds_and_prompt_are_separate():
    smoke = json.loads((run.DIRECTORY / "smoke_fixture.json").read_text())
    production = json.loads((run.old.DIRECTORY / "graphs.json").read_text())
    assert len(smoke["input_ids"]) == smoke["prompt_tokens"] == 233
    assert [s["cap"] for s in smoke["slots"]] == [8, 64, 256]
    assert not {s["seed"] for s in smoke["slots"]} & {s for g in production for s in g["seeds"]}
    assert all(g["messages"] != smoke["messages"] for g in production)


def test_blocked_preflight_cannot_start_production(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "frozen", lambda committed=False: {})
    monkeypatch.setattr(run, "ROOT", tmp_path)
    directory = tmp_path / "experiments/results"
    directory.mkdir(parents=True)
    (directory / "exp20b_preflight.json").write_text('{"status":"BLOCKED","frozen":{}}')
    with pytest.raises(ValueError, match="Production forbidden"):
        run.production(tmp_path)
