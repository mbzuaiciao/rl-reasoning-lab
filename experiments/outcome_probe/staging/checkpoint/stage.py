"""Approved CPU-only checkpoint identity check; exact-revision fallback, no inference."""

import hashlib
import json
import os
import shutil
import subprocess
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
# Trusted pinned upstream inventory, read before submitting this CPU job.
FILES = {
    "LICENSE": (11343, "6634c8cc3133b3848ec74b9f275acaaa1ea618ab"),
    "README.md": (4917, "b3327a17e2ffa52e0fd941a2810b18a9fd0e7d94"),
    "config.json": (660, "f81ead14ab072d65a07817f83a3ee0e5a1890d10"),
    "generation_config.json": (242, "dfc11073787daf1b0f9c0f1499487ab5f4c93738"),
    "merges.txt": (1671839, "20024bfe7c83998e9aeaf98a0cd6a2ce6306c2f0"),
    "tokenizer.json": (7031645, "443909a61d429dff23010e5bddd28ff530edda00"),
    "tokenizer_config.json": (7305, "07bfe0640cb5a0037f9322287fbfc682806cf672"),
    "vocab.json": (2776833, "4783fe10ac3adce15ac8f358ef5462739852c569"),
    "model.safetensors": (
        3087467144,
        "dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee",
    ),
}
WORK = Path("/kaggle/working")
report = {
    "status": "CHECKING",
    "gpu_requested": False,
    "checkpoint": MODEL,
    "revision": REVISION,
    "started_utc": datetime.now(UTC).isoformat(),
}
start = time.monotonic()


def save():
    report["elapsed_seconds"] = time.monotonic() - start
    (WORK / "checkpoint-receipt.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "files"}), flush=True)


def verify(root):
    verified = {}
    for name, (size, expected) in FILES.items():
        path = root / name
        if not path.is_file() or path.stat().st_size != size:
            raise ValueError(f"Missing/wrong-size file: {name}")
        sha = hashlib.sha256()
        git = hashlib.sha1(f"blob {size}\0".encode())
        with path.open("rb") as stream:
            while block := stream.read(8 * 1024**2):
                sha.update(block)
                if name != "model.safetensors":
                    git.update(block)
        if (sha.hexdigest() if name == "model.safetensors" else git.hexdigest()) != expected:
            raise ValueError(f"Pinned identity mismatch: {name}")
        verified[name] = {"bytes": size, "sha256": sha.hexdigest(), "upstream_identity": expected}
    return verified


def main():
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if shutil.which("nvidia-smi"):
        check = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
        )
        if check.returncode == 0 and check.stdout.strip():
            raise RuntimeError("Refusing checkpoint staging on an accelerator allocation")
    candidates = list(Path("/kaggle/input").rglob("model.safetensors"))
    candidates = [p.parent for p in candidates if p.stat().st_size == FILES["model.safetensors"][0]]
    try:
        if len(candidates) != 1:
            raise ValueError("Expected one hosted candidate")
        verified = verify(candidates[0])
        root = candidates[0]
        report["source"] = "verified_existing_kaggle_model"
    except ValueError as exc:
        report["hosted_identity_failure"] = str(exc)
        root = WORK / "checkpoint"
        root.mkdir()
        # Approved fallback is restricted to the exact nine files/revision.
        for name, (size, _) in FILES.items():
            url = f"https://huggingface.co/{MODEL}/resolve/{REVISION}/{name}"
            with (
                urllib.request.urlopen(url, timeout=120) as source,
                (root / name).open("wb") as dest,
            ):
                total = 0
                while block := source.read(8 * 1024**2):
                    total += len(block)
                    if total > size:
                        raise ValueError("Download exceeds approved artifact size")
                    dest.write(block)
        verified = verify(root)
        report["source"] = "approved_pinned_huggingface_fallback"
    report["files"] = verified
    report["snapshot_path"] = str(root)
    report["checkpoint_bytes"] = sum(x["bytes"] for x in verified.values())
    report["checkpoint_sha_manifest"] = {
        "checkpoint": MODEL,
        "revision": REVISION,
        "sha256": {name: v["sha256"] for name, v in verified.items()},
    }
    (WORK / "checkpoint-manifest.json").write_text(
        json.dumps(report["checkpoint_sha_manifest"], indent=2) + "\n"
    )
    report["working_bytes"] = sum(p.stat().st_size for p in WORK.rglob("*") if p.is_file())
    if report["working_bytes"] > 18 * 1024**3:
        raise RuntimeError("Approved working disk bound exceeded")
    report["status"] = "CHECKPOINT_IDENTITY_VERIFIED_CPU_ONLY"


if __name__ == "__main__":
    try:
        save()
        main()
    except Exception as exc:
        report.update(status="BLOCKED_CPU_CHECKPOINT", error=f"{type(exc).__name__}: {exc}")
    finally:
        report["finished_utc"] = datetime.now(UTC).isoformat()
        save()
