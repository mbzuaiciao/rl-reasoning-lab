"""Restore the existing verified environment for one CPU-only reference comparison."""

import base64
import hashlib
import io
import json
import os
import shutil
import subprocess
import time
import zipfile
from pathlib import Path

PAYLOAD = None  # The submitted copy embeds unchanged source plus compare.py.
PAYLOAD_SHA256 = None
root = Path("/kaggle/working")
runtime = root / "probe-runtime"
source = root / "reference-source"
receipt = {
    "started_epoch": time.time(),
    "gpu_requested": False,
    "model_inference": False,
    "optimizer_updates": 0,
    "installations": 0,
    "model_sources": [],
}
try:
    assert not runtime.exists() and not source.exists()
    archives = list(Path("/kaggle/input").rglob("probe-runtime.tar.gz"))
    assert len(archives) == 1
    with archives[0].open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    assert digest == "d3751604772259d1419065574843f3291d7c4b3bc879621de394789d1eeec8d9"
    receipt["archive_sha256"] = digest
    subprocess.run(["tar", "-xzf", str(archives[0]), "-C", str(root)], check=True)
    data = base64.b64decode(PAYLOAD)
    assert hashlib.sha256(data).hexdigest() == PAYLOAD_SHA256
    source.mkdir()
    with zipfile.ZipFile(io.BytesIO(data)) as bundle:
        bundle.extractall(source)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONPATH=str(source))
    command = [
        str(runtime / "venv/bin/python"),
        "-u",
        str(source / "experiments/outcome_probe/diagnosis/compare.py"),
    ]
    with (root / "comparison.log").open("w") as log:
        result = subprocess.run(
            command, cwd=source, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=120
        )
    receipt["comparison_returncode"] = result.returncode
    receipt["status"] = (
        "CPU_COMPARISON_COMPLETE" if result.returncode == 0 else "STOPPED_FOR_REVIEW"
    )
    print((root / "comparison.log").read_text(), flush=True)
    if result.returncode:
        raise RuntimeError("CPU reference comparison stopped; inspect retained results")
finally:
    # Remove only this job's restored copies before export; keep compact receipts.
    shutil.rmtree(runtime, ignore_errors=True)
    shutil.rmtree(source, ignore_errors=True)
    receipt["ended_epoch"] = time.time()
    (root / "diagnosis-receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
