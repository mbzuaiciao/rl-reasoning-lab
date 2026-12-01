"""CPU fixtures/mock outputs only: never model inference or optimizer execution."""

import builtins
import hashlib
import json
from collections import Counter

import pytest

from experiments.outcome_probe import probe as p
from experiments.outcome_probe.run import execute, verify_snapshot


def test_fixed_bank_references_policy_prompts_and_balance():
    result = p.validate_cpu()
    assert result["prompts"] == 16 and result["max_R_error"] < 1e-8
    items = p.load_bank()
    counts = Counter((x["reference"]["test"], x["reference"]["decision"]) for x in items)
    assert len(counts) == 4 and set(counts.values()) == {4}
    for stage in ("train", "diagnostic"):
        for test in ("paired_t", "pooled_t"):
            for decision in ("reject", "fail_to_reject"):
                subset = [
                    x
                    for x in items
                    if x["stage"] == stage
                    and x["reference"]["test"] == test
                    and x["reference"]["decision"] == decision
                ]
                assert len(subset) == 2
                assert sorted(x["reference"]["effect"] > 0 for x in subset) == [False, True]
    rendered = json.loads((p.HERE / "prompts.json").read_text())
    assert rendered == [p.messages(x) for x in items]
    assert len({json.dumps(x) for x in rendered}) == 16
    for x, m in zip(items, rendered, strict=True):
        assert m[0]["content"] == p.SYSTEM
        assert x["id"] not in json.dumps(m)
        assert x["stage"] not in m[1]["content"]
        assert '"reference"' not in json.dumps(m)
        assert all(
            word not in m[1]["content"]
            for word in ("reject", "statistic", "p=", "pooled_t", "paired_t")
        )
    # Effect magnitudes overlap: correct signal requires uncertainty, not a single magnitude threshold.
    reject = [
        abs(x["reference"]["effect"]) for x in items if x["reference"]["decision"] == "reject"
    ]
    nonreject = [
        abs(x["reference"]["effect"]) for x in items if x["reference"]["decision"] != "reject"
    ]
    assert min(reject) < max(nonreject)


def good_admission(devices=1):
    return {
        "investigator_approved": True,
        "approval_record": "CPU MOCK ONLY",
        "free_only": True,
        "current_free_device_gpu_hours": 2.0,
        "quota_checked_epoch": 1000,
        "allocated_device_count": devices,
        "allocation_start_epoch": 900,
        "active_monitoring": True,
        "paid_scaling_disabled": True,
        "monitoring_record": "CPU MOCK ONLY",
        "cancel_after_submission_seconds": 3300,
        "checkpoint_hash_manifest": "fixture-only.json",
        "environment_verified": True,
        "checkpoint_verified": True,
        "native_prompt_lengths_verified": True,
        "remaining_forecast_seconds": {
            "load": 60,
            "diagnostic": 120,
            "train": 120,
            "save_reload": 60,
        },
    }


@pytest.mark.parametrize("devices", [1, 2])
def test_device_time_counts_startup_and_idle_allocated_cards(devices):
    a = good_admission(devices)
    assert p.admission_errors(a, 1000) == []
    cutoff = 900 + 7200 / devices - 120
    p.check_deadline(a, cutoff - 0.001)
    with pytest.raises(RuntimeError, match="deadline"):
        p.check_deadline(a, cutoff)
    a["remaining_forecast_seconds"]["train"] = 6000
    assert any("forecast" in x for x in p.admission_errors(a, 1000))


def test_operational_amendment_preserves_original_freeze_and_scientific_configuration():
    original = json.loads((p.HERE / "config.json").read_text())
    assert original["limits"]["device_gpu_seconds"] == 1800
    effective = json.loads(json.dumps(original))
    effective["limits"]["device_gpu_seconds"] = 7200
    assert p.CONFIG == effective
    freeze = p.HERE / "freeze.json"
    assert hashlib.sha256(freeze.read_bytes()).hexdigest() == p.OPERATIONS["base_freeze_sha256"]
    assert set(p.OPERATIONS["amended_source_sha256"]) == {"probe.py"}
    assert p.OPERATIONS["execution_authorized"]
    assert p.OPERATIONS["native_timeout_seconds"] == 3000


def test_two_device_forecast_boundary_still_reserves_shutdown_and_contingency():
    a = good_admission(2)
    a["remaining_forecast_seconds"]["train"] = 2464
    assert p.admission_errors(a, 1000) == []
    a["remaining_forecast_seconds"]["train"] += 0.001
    assert any("forecast" in x for x in p.admission_errors(a, 1000))
    a["remaining_forecast_seconds"]["train"] = 120
    a["active_monitoring"] = False
    assert "active_monitoring" in p.admission_errors(a, 1000)


def test_staging_submissions_are_private_cpu_only_and_separate_from_probe():
    for phase in ("checkpoint", "environment"):
        metadata = json.loads((p.HERE / "staging" / phase / "kernel-metadata.json").read_text())
        assert metadata["enable_gpu"] is False and metadata["enable_tpu"] is False
        assert metadata["is_private"] is True
        assert metadata["code_file"] == "stage.py"


def test_cpu_staging_receipts_close_only_cpu_gates_and_preserve_provenance():
    root = p.HERE / "staging/receipts"
    checkpoint = json.loads((root / "checkpoint/checkpoint-receipt.json").read_text())
    manifest = json.loads((root / "checkpoint/checkpoint-manifest.json").read_text())
    env = json.loads((root / "environment/environment-receipt.json").read_text())
    assert checkpoint["status"] == "CHECKPOINT_IDENTITY_VERIFIED_CPU_ONLY"
    assert checkpoint["source"] == "verified_existing_kaggle_model"
    assert checkpoint["checkpoint_bytes"] == 3098971928
    assert manifest["revision"] == p.CONFIG["revision"]
    assert env["status"] == "CPU_ENVIRONMENT_STAGED_AND_VERIFIED"
    assert env["gpu_requested"] is False and env["model_inference"] is False
    assert env["optimizer_updates"] == 0 and env["restore_verified"] is True
    assert env["compatibility"]["packages"] == p.CONFIG["packages"]
    assert env["compatibility"]["cuda_devices"] == 0
    assert env["compatibility"]["torch_cuda"] == "12.8"
    assert env["compatibility"]["cpu_cast"]["nonfinite_source"] == 0
    assert env["compatibility"]["cpu_cast"]["nonfinite_fp16"] == 0
    assert env["compatibility"]["tokenizer"] == env["restored_compatibility"]["tokenizer"]
    assert len(env["compatibility"]["tokenizer"]["lengths"]) == 16
    assert env["compatibility"]["tokenizer"]["max_length"] == 214
    assert env["runtime_unpacked_bytes"] <= 12 * 1024**3
    assert env["environment_archive"]["bytes"] <= 5 * 1024**3
    assert env["max_observed_working_bytes"] <= 18 * 1024**3
    assert env["max_observed_scratch_bytes"] <= 6 * 1024**3
    assert len(env["wheels"]) == 61
    assert sum(x["bytes"] for x in env["wheels"]) == env["wheel_bytes"]
    lock = (root / "environment/requirements-lock.txt").read_text()
    assert all(
        f"{w['name']}=={w['version']} --hash=sha256:{w['sha256']}" in lock for w in env["wheels"]
    )
    for submission in json.loads((root / "submissions.json").read_text()):
        source = p.HERE / "staging" / submission["phase"] / "stage.py"
        assert hashlib.sha256(source.read_bytes()).hexdigest() == submission["source_sha256"]


@pytest.mark.parametrize(
    "key,value",
    [
        ("investigator_approved", False),
        ("active_monitoring", False),
        ("paid_scaling_disabled", False),
        ("monitoring_record", None),
        ("free_only", False),
        ("current_free_device_gpu_hours", 1.99),
        ("allocated_device_count", True),
        ("allocated_device_count", 3),
        ("quota_checked_epoch", 600),
        ("quota_checked_epoch", 1001),
        ("allocation_start_epoch", 1001),
        ("cancel_after_submission_seconds", 3301),
        ("cancel_after_submission_seconds", None),
        ("environment_verified", False),
        ("checkpoint_verified", False),
        ("native_prompt_lengths_verified", False),
        ("approval_record", None),
        ("checkpoint_hash_manifest", None),
    ],
)
def test_admission_fails_closed(key, value):
    a = good_admission()
    a[key] = value
    assert p.admission_errors(a, 1000)


def test_example_blocks_before_imports_or_filesystem_mutations(tmp_path, monkeypatch):
    a = json.loads((p.HERE / "admission.example.json").read_text())
    original = builtins.__import__

    def no_training_import(name, *args, **kwargs):
        assert name.split(".")[0] not in {
            "torch",
            "transformers",
            "trl",
            "peft",
            "datasets",
            "accelerate",
        }
        return original(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", no_training_import)
    with pytest.raises(RuntimeError, match="BLOCKED"):
        execute(a, tmp_path / "nonexistent", tmp_path / "out", tmp_path / "telemetry")
    assert not (tmp_path / "out").exists()


def mock_text(item, *, wrong_decision=False, wrong_se=False):
    r = item["reference"]
    d = r["decision"]
    if wrong_decision:
        d = "reject" if d == "fail_to_reject" else "fail_to_reject"
    se = 1000 if wrong_se else r["se"]
    return (
        f'{{"test":"{r["test"]}","effect":{r["effect"]:.4f},"se":{se:.4f},'
        f'"statistic":{r["statistic"]:.4f},"p":{r["p"]:.6f},"decision":"{d}"}}'
    )


def add_mock(records, item, mode="mixed", truncated=False):
    if mode == "mixed":
        texts = [
            mock_text(item),
            mock_text(item),
            mock_text(item, wrong_decision=True),
            mock_text(item, wrong_decision=True, wrong_se=True),
        ]
    else:
        texts = [mock_text(item)] * 4
    tokens = [[5] * 191 + [2] if not truncated else [5] * 192 for _ in range(4)]
    return records.add([item["id"]] * 4, texts, tokens, 2, item["stage"])


def test_mock_reward_axes_variance_and_gate_counters_are_independent():
    items = p.load_bank()
    r = p.Records(items)
    for item in items:
        rewards, groups = add_mock(r, item)
        assert rewards == [1, 1, 0, 0]
        assert groups[0]["advantages"] == [0.5, 0.5, -0.5, -0.5]
    assert len(r.rows) == 64 and len(r.groups) == 16
    assert sum(x["tokens"] for x in r.rows) == 12288
    result = r.result(updates=2, finite=True, changed=True, reloaded=True, nvml_peak_gib=12.5)
    assert result["status"] == "PASS"  # Synthetic fixture gate only; never model performance.
    assert result["rates_observed"] == {"D": 0.5, "E": 0.75, "F": 1.0, "truncated": 0.0}
    assert (
        r.result(updates=3, finite=True, changed=True, reloaded=True, nvml_peak_gib=12.0)["status"]
        != "PASS"
    )
    with pytest.raises(ValueError, match="cap"):
        add_mock(r, items[0])


def test_constant_groups_get_zero_advantages_and_saturation_stops():
    items = p.load_bank()
    r = p.Records(items)
    batch = []
    for item in items[:4]:
        rewards, groups = add_mock(r, item, "constant")
        assert rewards == [1] * 4 and groups[0]["advantages"] == [0.0] * 4
        batch += groups
    assert not p.saturated([batch])
    assert p.saturated([batch, batch])
    assert not p.saturated([batch, [{"mixed": True}] * 4])


@pytest.mark.parametrize(
    "failure", ["finite", "changed", "reloaded", "peak", "format", "truncation", "incomplete"]
)
def test_each_required_gate_can_fail_without_selecting_responses(failure):
    items = p.load_bank()
    r = p.Records(items)
    for i, item in enumerate(items if failure != "incomplete" else items[:-1]):
        add_mock(r, item, truncated=failure == "truncation" and i == 0)
    if failure == "format":
        for row in r.rows[:7]:
            row["F"] = 0
    result = r.result(
        updates=2,
        finite=failure != "finite",
        changed=failure != "changed",
        reloaded=failure != "reloaded",
        nvml_peak_gib=12.6 if failure == "peak" else 12.0,
    )
    assert result["status"] != "PASS"
    assert result["planned_completions"] == 64


def test_missing_external_telemetry_cannot_pass_and_reward_variance_is_not_learning():
    r = p.Records(p.load_bank())
    result = r.result(updates=0, finite=False, changed=False, reloaded=False, nvml_peak_gib=None)
    assert result["status"] == "NOT_ESTABLISHED"
    assert result["rates_observed"]["D"] is None
    assert result["interpretation"].startswith("Technical/reward")


def test_no_resampling_wrong_stage_misaligned_or_overlength_completions():
    items = p.load_bank()
    r = p.Records(items)
    add_mock(r, items[0])
    with pytest.raises(ValueError, match="resampled"):
        add_mock(r, items[0])
    with pytest.raises(ValueError, match="stage"):
        r.add([items[1]["id"]] * 4, [mock_text(items[1])] * 4, [[2]] * 4, 2, "diagnostic")
    with pytest.raises(ValueError, match="Unaligned"):
        r.add([items[1]["id"]], [mock_text(items[1])], [[2]], 2, "train")
    with pytest.raises(ValueError, match="Token cap"):
        r.add([items[1]["id"]] * 4, [mock_text(items[1])] * 4, [[5] * 193] * 4, 2, "train")


def test_snapshot_manifest_validation_uses_tiny_cpu_file_stubs_only(tmp_path):
    snap = tmp_path / "fixture"
    snap.mkdir()
    names = ["config.json", "tokenizer.json", "tokenizer_config.json", "model.safetensors"]
    for name in names:
        (snap / name).write_bytes(b"CPU TEST STUB; NOT MODEL WEIGHTS")
    m = {
        "checkpoint": p.CONFIG["checkpoint"],
        "revision": p.CONFIG["revision"],
        "sha256": {name: hashlib.sha256((snap / name).read_bytes()).hexdigest() for name in names},
    }
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(m))
    verify_snapshot(snap, manifest)
    (snap / "model.safetensors").write_bytes(b"changed fixture")
    with pytest.raises(ValueError, match="hash mismatch"):
        verify_snapshot(snap, manifest)


def test_exact_batch_step_and_candidate_source_audit():
    c = p.CONFIG["trainer"]
    assert (
        c["max_steps"] == 2
        and c["generation_batch_size"] == 16
        and c["gradient_accumulation_steps"] == 16
    )
    assert c["num_generations"] == 4 and c["num_iterations"] == 1 and not c["shuffle_dataset"]
    assert c["max_steps"] * c["generation_batch_size"] == 32
    assert c["scale_rewards"] == "none" and c["loss_type"] == "dr_grpo" and c["beta"] == 0.01
    assert not c["mask_truncated_completions"] and not c["use_vllm"]
    assert json.loads((p.HERE / "api_audit.json").read_text())["unsupported_argument_names"] == []


def test_monitored_policy_does_not_claim_guaranteed_release():
    a = good_admission(2)
    a["external_hard_stop_verified"] = False
    a["release_latency_bound_seconds"] = None
    assert p.admission_errors(a, 1000) == []
    assert "not guaranteed" in p.OPERATIONS["resource_policy"]


def test_staged_environment_reference_roundoff_regression(monkeypatch):
    """Replay all actual CPU diagnosis values; the former exact check fails d05."""
    from dataclasses import asdict

    report = json.loads((p.HERE / "diagnosis/receipts/reference-comparison.json").read_text())
    bank = json.loads((p.HERE / "development.json").read_text())["items"]
    by_id = {row["id"]: row for row in report["tasks"]}
    recomputed = {
        p.Summary(**item["summary"]): p.Reference(
            test=by_id[item["id"]]["categorical"]["recomputed_test"],
            decision=by_id[item["id"]]["categorical"]["recomputed_decision"],
            **{key: value["recomputed"] for key, value in by_id[item["id"]]["fields"].items()},
        )
        for item in bank
    }
    assert report["original_load_bank_error"] == "Reference drift; stop for review"
    assert [row["id"] for row in report["mismatches_recomputed_frozen"]] == [
        "d05",
        "d06",
        "d07",
        "d09",
        "d13",
        "d15",
    ]
    assert any(
        asdict(recomputed[p.Summary(**item["summary"])]) != item["reference"] for item in bank
    )
    monkeypatch.setattr(p, "reference", recomputed.__getitem__)
    assert p.load_bank() == bank


@pytest.mark.parametrize("field", ["effect", "se", "statistic", "p"])
@pytest.mark.parametrize("outside", [False, True])
def test_reference_integrity_absolute_tolerance_boundary(monkeypatch, field, outside):
    import math
    from dataclasses import replace

    bank = p.load_bank()
    target = p.Summary(**bank[0]["summary"])
    original = p.reference
    baseline = getattr(original(target), field)
    direction = math.inf if outside else baseline
    candidate = math.nextafter(baseline + 1e-8, direction)
    assert (abs(candidate - baseline) > 1e-8) == outside
    monkeypatch.setattr(
        p,
        "reference",
        lambda s: replace(original(s), **{field: candidate}) if s == target else original(s),
    )
    if outside:
        with pytest.raises(ValueError, match="Reference drift"):
            p.load_bank()
    else:
        assert p.load_bank() == bank


@pytest.mark.parametrize(
    "field,value",
    [
        ("df", 22 + 5e-9),
        ("test", "paired_t"),
        ("decision", "fail_to_reject"),
        ("p", float("nan")),
        ("p", float("inf")),
    ],
)
def test_reference_integrity_still_rejects_exact_field_or_nonfinite_drift(
    monkeypatch, field, value
):
    from dataclasses import replace

    target = p.Summary(**p.load_bank()[0]["summary"])
    original = p.reference
    monkeypatch.setattr(
        p,
        "reference",
        lambda s: replace(original(s), **{field: value}) if s == target else original(s),
    )
    with pytest.raises(ValueError, match="Reference drift"):
        p.load_bank()
