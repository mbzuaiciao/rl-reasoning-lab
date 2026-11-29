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
from pathlib import Path

ADMISSION = {
    "transfer_approved": False,
    "checkpoint_attached_verified": False,
    "allocation_cap_verified": False,
    "free_gpu_only": True,
    "accelerator": "NvidiaTeslaT4",
    "quota_remaining_seconds": 0,
    "platform_session_timeout_seconds": 2400,
    "budget_started_utc": None,
    "allocation_deadline_utc": None,
    "source_bundle_sha256": None,
    "source_freeze_sha256": None,
}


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


def main():
    if not all(
        ADMISSION.get(k) is True
        for k in ("transfer_approved", "checkpoint_attached_verified", "allocation_cap_verified")
    ):
        raise RuntimeError("EXP-020C is blocked: transfer and allocation-cap admission pending")
    dataset = Path("/kaggle/input/exp20c-smollm3-a07cc9a")
    root = prepare_sources(dataset, Path("/kaggle/working/exp20c-source"), ADMISSION)
    sys.path[:0] = [str(root / "src"), str(root / "experiments")]
    receipt = Path("/kaggle/working/exp20c-admission.json")
    receipt.write_text(json.dumps(ADMISSION, indent=2) + "\n")
    sys.argv = [
        str(root / "experiments/exp20c_kaggle.py"),
        "--snapshot",
        str(dataset / "checkpoint"),
        "--output",
        "/kaggle/working/exp20c-output",
        "--admission",
        str(receipt),
    ]
    runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    main()
