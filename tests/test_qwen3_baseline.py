"""Boundary checks for the inference-only screen; never imports model libraries."""

import hashlib
import json
from types import SimpleNamespace

import pytest

from experiments.qwen3_baseline_readiness import run
from experiments.qwen3_baseline_readiness.run import (
    completion_status,
    execute,
    impossible,
    split_completion,
)


def test_deadline_interruptions_are_not_token_caps_or_completed_eos():
    assert completion_status([42] * 191, [151645, 151643], True)[1] == "deadline_interrupted"
    assert completion_status([42] * 192, [151645, 151643], True)[1] == "token_cap"
    assert completion_status([42, 151645, 151643], [151645, 151643], True) == (
        [42, 151645],
        "native_eos",
    )
    assert completion_status([42], [151645, 151643], False)[1] == "unexpected_interruption"


def rows(n, d=0, e=0, f=0, truncated=0):
    return [
        {"score": {"D": int(i < d), "E": int(i < e), "F": int(i < f)}, "truncated": i < truncated}
        for i in range(n)
    ]


def groups(n, mixed=0):
    return [{"rewards": [1, 0, 0, 0] if i < mixed else [0, 0, 0, 0]} for i in range(n)]


@pytest.mark.parametrize("eos", [151645, 151643])
def test_native_eos_and_finished_row_padding(eos):
    assert split_completion([42, eos, 151643, 151643], [151645, 151643]) == ([42, eos], False)
    assert split_completion([42] * 192, [151645, 151643]) == ([42] * 192, True)


def test_format_impossibility_stops_before_more_sampling():
    assert not impossible(rows(28, d=10, e=5, f=22), groups(7, mixed=2))
    assert impossible(rows(28, d=10, e=5, f=21), groups(7, mixed=2)) == ["F cannot reach 58/64"]


@pytest.mark.parametrize(
    "data,g,reason",
    [
        (rows(52, e=10, f=52), groups(13, 4), "D cannot reach"),
        (rows(58, d=20, f=58), groups(14, 4), "E cannot reach"),
        (rows(60, d=58, e=10, f=60), groups(15, 4), "D cannot reach"),
        (rows(60, d=20, e=58, f=60), groups(15, 4), "E cannot reach"),
        (rows(52, d=20, e=10, f=52), groups(13), "mixed groups cannot reach"),
        (rows(8, d=4, e=4, f=4, truncated=4), groups(2, 1), "truncations exceed"),
    ],
)
def test_other_prospective_stop_bounds(data, g, reason):
    assert any(reason in failure for failure in impossible(data, g))


def test_exact_acceptance_boundary_and_planned_denominator():
    assert not impossible(rows(64, d=13, e=7, f=58, truncated=3), groups(16, 4))
    assert impossible(rows(64, d=13, e=7, f=57), groups(16, 4)) == ["F cannot reach 58/64"]
    # An incomplete run can still be possible; that does not make it a complete PASS.
    assert not impossible(rows(4, d=1, e=1, f=4), groups(1, 1))


def test_cpu_approval_cannot_authorize_inference(tmp_path):
    approval = tmp_path / "approval.json"
    approval.write_text(
        json.dumps({"scope": "cpu_checkpoint_verification", "investigator_approved": True})
    )
    with pytest.raises(RuntimeError, match="Separate GPU execution approval"):
        execute(SimpleNamespace(approval=approval))


@pytest.mark.parametrize("corrupt", [None, "weight", "config"])
def test_snapshot_identity_is_bound_to_upstream_not_manifest(tmp_path, monkeypatch, corrupt):
    names = [
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "merges.txt",
        "vocab.json",
        "model.safetensors.index.json",
        "model.safetensors",
    ]
    inventory, files = [], {}
    for name in names:
        data = b"original"
        (tmp_path / name).write_bytes(data)
        entry = {
            "rfilename": name,
            "size": len(data),
            "blobId": hashlib.sha1(b"blob 8\0" + data).hexdigest(),
        }
        if name.endswith(".safetensors"):
            entry["lfs"] = {"sha256": hashlib.sha256(data).hexdigest()}
        inventory.append(entry)
        files[name] = {"sha256": hashlib.sha256(data).hexdigest()}
    meta = {"model": "pinned-model", "revision": "pinned-revision", "siblings": inventory}
    (tmp_path / "upstream_metadata.json").write_text(json.dumps(meta))
    monkeypatch.setattr(run, "HERE", tmp_path)
    manifest = {"model": meta["model"], "revision": meta["revision"], "files": files}
    if corrupt:
        name = "model.safetensors" if corrupt == "weight" else "config.json"
        (tmp_path / name).write_bytes(b"corrupt!")
        # A rewritten manifest cannot legitimize changed upstream bytes.
        files[name]["sha256"] = hashlib.sha256(b"corrupt!").hexdigest()
        with pytest.raises(ValueError, match="Upstream"):
            run.verify_artifacts(tmp_path, tmp_path, manifest)
    else:
        assert run.verify_artifacts(tmp_path, tmp_path, manifest) == meta
