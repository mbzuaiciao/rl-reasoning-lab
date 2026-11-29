"""Offline admission, immutable identity and source-transfer controls. No CUDA calls."""

import importlib.util
import io
import json
import tarfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from experiments import exp20c_kaggle as run

NOW = datetime(2026, 11, 29, 4, tzinfo=UTC)


def receipt():
    return dict(
        transfer_approved=True,
        checkpoint_attached_verified=True,
        allocation_cap_verified=True,
        free_gpu_only=True,
        accelerator="NvidiaTeslaT4",
        quota_remaining_seconds=108000,
        platform_session_timeout_seconds=2400,
        budget_started_utc=NOW.isoformat(),
        allocation_deadline_utc=(NOW + timedelta(seconds=2700)).isoformat(),
    )


def test_admission_respects_absolute_45_minute_budget():
    assert run.admission(receipt(), NOW) == 2700
    assert run.admission(receipt(), NOW + timedelta(seconds=100)) == 2600
    with pytest.raises(ValueError, match="Insufficient allocation"):
        run.admission(receipt(), NOW + timedelta(seconds=500))


@pytest.mark.parametrize(
    "key,value",
    [
        ("transfer_approved", False),
        ("allocation_cap_verified", False),
        ("checkpoint_attached_verified", False),
        ("free_gpu_only", False),
        ("accelerator", "NvidiaL4"),
        ("quota_remaining_seconds", 100),
        ("platform_session_timeout_seconds", 2701),
    ],
)
def test_unapproved_or_unbounded_admission_is_rejected(key, value):
    data = receipt()
    data[key] = value
    with pytest.raises(ValueError):
        run.admission(data, NOW)


def test_blocked_run_does_not_create_attempt_or_touch_cuda(tmp_path):
    with pytest.raises(ValueError, match="evidence required"):
        run.run(tmp_path, tmp_path / "out", {})
    assert not (tmp_path / "out").exists()


def load_launcher():
    spec = importlib.util.spec_from_file_location("exp20c_launch", run.DIRECTORY / "launch.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_prepared_launch_is_closed_pending_real_evidence():
    with pytest.raises(RuntimeError, match="admission pending"):
        load_launcher().main()


def test_source_extraction_rejects_traversal(tmp_path):
    module = load_launcher()
    for index, name in enumerate(("../escape.py", "/absolute.py")):
        archive = tmp_path / f"bad{index}.tgz"
        with tarfile.open(archive, "w:gz") as handle:
            info = tarfile.TarInfo(name)
            info.size = 1
            handle.addfile(info, io.BytesIO(b"x"))
        with pytest.raises(ValueError, match="Unsafe"):
            module.extract_sources(archive, tmp_path / f"unpack{index}")


def test_access_artifact_records_only_measured_local_state():
    data = json.loads((run.ROOT / "experiments/results/exp20c_access_preflight.json").read_text())
    assert data["status"] == "BLOCKED"
    assert data["gpu_quota"]["remaining"] == "30.00h"
    assert data["local_checkpoint"]["total_bytes"] == 6167528915
    assert data["gpu_device"] is data["gpu_memory_bytes"] is data["runtime_feasibility"] is None
    assert (
        data["gpu_jobs_started"]
        == data["gpu_seconds_consumed"]
        == data["production_completions"]
        == 0
    )
    assert data["transfer_approved"] is data["allocation_cap_verified"] is False


def test_source_freeze_and_old_outcomes_stay_intact():
    run.verify_sources()
    old = json.loads((run.ROOT / "experiments/results/exp20_stage1.json").read_text())
    previous = json.loads((run.ROOT / "experiments/results/exp20b_preflight.json").read_text())
    assert old["status"] == "INCONCLUSIVE" and len(old["rows"]) == 19
    assert previous["status"] == "BLOCKED" and len(previous["rows"]) == 3


def test_transfer_manifest_and_archive_are_exact(tmp_path):
    manifest = json.loads((run.DIRECTORY / "transfer_manifest.json").read_text())
    archive = run.DIRECTORY / "source_bundle.tar.gz"
    assert manifest["visibility"] == "private" and manifest["transfer_approved"] is False
    assert manifest["total_bytes"] == sum(f["bytes"] for f in manifest["files"].values())
    assert manifest["files"][archive.name]["sha256"] == run.old.digest(archive)
    extracted = tmp_path / "source"
    load_launcher().extract_sources(archive, extracted)
    pins = json.loads((extracted / "experiments/exp20c/source_freeze.json").read_text())
    for name, expected in pins.items():
        assert run.old.digest(extracted / name) == expected
    with tarfile.open(archive, "r:gz") as packed:
        assert all(m.isfile() and ".." not in Path(m.name).parts for m in packed.getmembers())
        assert all(
            not m.name.endswith((".safetensors", "kaggle.json")) for m in packed.getmembers()
        )


def test_prepared_metadata_has_no_network_or_alternate_device():
    metadata = json.loads((run.DIRECTORY / "kernel-metadata.json").read_text())
    assert metadata["is_private"] is True
    assert metadata["enable_internet"] is False
    assert metadata["machine_shape"] == "NvidiaTeslaT4"
    assert metadata["model_sources"] == []
    assert metadata["dataset_sources"] == ["chingchao/exp20c-smollm3-a07cc9a"]


@pytest.mark.parametrize("mutation", [None, "source", "manifest", "extra", "symlink"])
def test_kaggle_expanded_sources_require_exact_pinned_contents(tmp_path, mutation):
    launcher = load_launcher()
    expanded = tmp_path / "source_bundle"
    launcher.extract_sources(run.DIRECTORY / "source_bundle.tar.gz", expanded)
    freeze = expanded / "experiments/exp20c/source_freeze.json"
    evidence = dict(source_freeze_sha256=run.old.digest(freeze))
    if mutation == "source":
        (expanded / "experiments/exp20c_kaggle.py").write_text("changed")
    elif mutation == "manifest":
        freeze.write_text("{}")
    elif mutation == "extra":
        (expanded / "extra.py").write_text("unapproved")
    elif mutation == "symlink":
        (expanded / "alias.py").symlink_to(freeze)
    if mutation:
        with pytest.raises(ValueError, match="source"):
            launcher.prepare_sources(tmp_path, tmp_path / "unused", evidence)
    else:
        assert launcher.prepare_sources(tmp_path, tmp_path / "unused", evidence) == expanded
    assert not (tmp_path / "unused").exists()


def test_main_uses_cpu_verified_mount_and_frozen_checksum(tmp_path, monkeypatch):
    launcher = load_launcher()
    check = json.loads((run.ROOT / "experiments/results/exp20c_cpu_path_check.json").read_text())
    (match,) = check["matches"]
    assert check["status"] == "PASS" and match["checksum_matches"]
    verified_mount = Path(match["path"]).parents[3]
    local_mount = tmp_path / verified_mount.relative_to("/kaggle/input")
    launcher.extract_sources(run.DIRECTORY / "source_bundle.tar.gz", local_mount / "source_bundle")
    evidence = json.loads((run.DIRECTORY / "retry_submission/admission.json").read_text())
    assert evidence["source_freeze_sha256"] == check["expected_sha256"] == match["sha256"]
    prepare_sources = launcher.prepare_sources

    class SourcesVerified(Exception):
        pass

    def check_sources(dataset, _destination, receipt):
        assert dataset == verified_mount
        root = prepare_sources(local_mount, tmp_path / "unused", receipt)
        assert run.old.digest(root / "experiments/exp20c/source_freeze.json") == match["sha256"]
        raise SourcesVerified  # Stop before working-file writes or runner/model imports.

    monkeypatch.setattr(launcher, "ADMISSION", evidence)
    monkeypatch.setattr(launcher, "attended_admission", lambda _receipt: 2700)
    monkeypatch.setattr(launcher, "prepare_sources", check_sources)
    with pytest.raises(SourcesVerified):
        launcher.main()


def test_attended_exception_preserves_common_limits_without_claiming_guarantee():
    launcher = load_launcher()
    data = dict(
        receipt(),
        allocation_cap_verified=False,
        attended_exception_approved=True,
        manual_stop_committed=True,
        setup_deallocation_uncertainty_accepted=True,
    )
    assert launcher.attended_admission(data, NOW) == 2700
    assert data["allocation_cap_verified"] is False
    for key in (
        "transfer_approved",
        "checkpoint_attached_verified",
        "free_gpu_only",
        "attended_exception_approved",
        "manual_stop_committed",
        "setup_deallocation_uncertainty_accepted",
    ):
        with pytest.raises(RuntimeError, match="admission pending"):
            launcher.attended_admission(dict(data, **{key: False}), NOW)
    for key, value in (
        ("accelerator", "NvidiaL4"),
        ("quota_remaining_seconds", 100),
        ("platform_session_timeout_seconds", 2700),
        ("allocation_deadline_utc", (NOW + timedelta(seconds=2701)).isoformat()),
    ):
        with pytest.raises(ValueError):
            launcher.attended_admission(dict(data, **{key: value}), NOW)
    with pytest.raises(ValueError, match="Insufficient time"):
        launcher.attended_admission(data, NOW + timedelta(seconds=500))
