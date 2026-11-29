"""Prepared Kaggle script; do not submit before transfer/cap admission is verified.

Kaggle metadata disables Internet. The controller must fill this receipt with
fresh, externally verified evidence and freeze the rendered script before launch.
No credentials belong here. The template deliberately cannot execute a GPU job.
"""

import hashlib
import json
import runpy
import shutil
import sys
import tarfile
from datetime import UTC, datetime
from pathlib import Path

ADMISSION = {'accelerator': 'NvidiaTeslaT4',
 'allocation_cap_verified': False,
 'allocation_deadline_utc': '2026-11-29T19:27:12.772525+00:00',
 'attempt_label': 'EXP-020C-approved-retry',
 'attended_exception_approved': True,
 'budget_started_utc': '2026-11-29T18:42:12.772525+00:00',
 'cancel_promptly_at_startup_expiry': True,
 'checkpoint_attached_verified': True,
 'dataset_version': 1,
 'expected_kernel_version': 2,
 'free_gpu_only': True,
 'manual_stop_committed': True,
 'platform_session_timeout_seconds': 2400,
 'quota_remaining_seconds': 108000,
 'resource_policy': 'One explicitly approved attended retry; original 480-second startup '
                    'window, 2400-second platform timeout, 2700-second absolute deadline',
 'retry_authorized': True,
 'setup_deallocation_uncertainty_accepted': True,
 'source_bundle_sha256': '47c84b3617de4f4c466174f347ed338b341f0b684f6b243d250aad7dd04909cc',
 'source_freeze_sha256': '6fc8e21e4d4f4b571feef8edb4144bbfeba05de550d5b22be8160d6dfc15d160',
 'startup_deadline_utc': '2026-11-29T18:50:12.772525+00:00',
 'transfer_approved': True}


def extract_sources(archive, destination):
    """Extract only the regular relative files emitted by the source packager."""
    destination.mkdir(parents=True, exist_ok=False)
    with tarfile.open(archive, "r:gz") as source:
        for member in source.getmembers():
            name = Path(member.name)
            if not member.isfile() or name.is_absolute() or ".." in name.parts:
                raise ValueError("Unsafe source archive member")
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with source.extractfile(member) as incoming, target.open("xb") as outgoing:
                shutil.copyfileobj(incoming, outgoing)


def prepare_sources(dataset, destination, receipt):
    """Accept the original archive or Kaggle's hash-identical expanded layout."""
    archive = dataset / "source_bundle.tar.gz"
    if archive.is_file():
        with archive.open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != receipt["source_bundle_sha256"]:
                raise ValueError("Source transfer hash mismatch")
        extract_sources(archive, destination)
        return destination
    root = dataset / "source_bundle"
    freeze_name = "experiments/exp20c/source_freeze.json"
    content = (root / freeze_name).read_bytes()
    if hashlib.sha256(content).hexdigest() != receipt["source_freeze_sha256"]:
        raise ValueError("Expanded source manifest hash mismatch")
    pins = json.loads(content)
    paths = list(root.rglob("*"))
    if any(p.is_symlink() for p in paths) or {
        p.relative_to(root).as_posix() for p in paths if p.is_file()
    } != {*pins, freeze_name}:
        raise ValueError("Unexpected expanded source inventory")
    for name, expected in pins.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Expanded source hash mismatch: {name}")
    return root


def attended_admission(receipt, now=None):
    """Approved resource exception; never represent the total cap as verified."""
    if (
        not all(
            receipt.get(k) is True
            for k in (
                "transfer_approved",
                "checkpoint_attached_verified",
                "free_gpu_only",
                "attended_exception_approved",
                "manual_stop_committed",
                "setup_deallocation_uncertainty_accepted",
            )
        )
        or receipt.get("allocation_cap_verified") is not False
    ):
        raise RuntimeError("EXP-020C is blocked: transfer and allocation-cap admission pending")
    if (
        receipt.get("accelerator") != "NvidiaTeslaT4"
        or receipt.get("quota_remaining_seconds", 0) < 5400
        or receipt.get("platform_session_timeout_seconds") != 2400
    ):
        raise ValueError("Exact T4, quota reserve and 2,400-second timeout required")
    start = datetime.fromisoformat(receipt["budget_started_utc"])
    deadline = datetime.fromisoformat(receipt["allocation_deadline_utc"])
    now = now or datetime.now(UTC)
    if start.utcoffset() is None or deadline.utcoffset() is None:
        raise ValueError("Admission times must include a timezone")
    if not 0 < (deadline - start).total_seconds() <= 2700 or now < start:
        raise ValueError("Invalid attended allocation window")
    remaining = (deadline - now).total_seconds()
    if remaining < 300 + 1800 + 120:
        raise ValueError("Insufficient time for setup, smoke and production")
    return remaining


def main():
    attended_admission(ADMISSION)
    dataset = Path("/kaggle/input/exp20c-smollm3-a07cc9a")
    root = prepare_sources(dataset, Path("/kaggle/working/exp20c-source"), ADMISSION)
    sys.path[:0] = [str(root / "src"), str(root / "experiments")]
    receipt = Path("/kaggle/working/exp20c-admission.json")
    receipt.write_text(json.dumps(ADMISSION, indent=2) + "\n")
    # Only the resource admission policy changes. The hash-verified runner,
    # scientific gates, generation and scoring remain byte-identical.
    runner = runpy.run_path(str(root / "experiments/exp20c_kaggle.py"))
    runner["run"].__globals__["admission"] = attended_admission
    runner["run"](dataset / "checkpoint", Path("/kaggle/working/exp20c-output"), ADMISSION)


if __name__ == "__main__":
    main()
