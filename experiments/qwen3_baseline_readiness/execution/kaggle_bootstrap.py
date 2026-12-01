"""One-shot Kaggle wrapper: restore approved artifacts and invoke the frozen runner once.

Submission prep embeds the small source ZIP and admission JSON below. Standard
nvidia-smi samples both allocated cards; no trainer or scheduling implementation.
"""

import base64
import hashlib
import io
import json
import os
import shutil
import subprocess
import time
import traceback
import zipfile
from pathlib import Path

PAYLOAD = None  # Replaced only in the submitted copy.
PAYLOAD_SHA256 = None
ADMISSION = None
ROOT = Path("/kaggle/working")


def write(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def main():
    receipt = {"bootstrap_start_epoch": time.time(), "runner_invocations": 0}
    child = None
    peaks, counts = [0.0, 0.0], [0, 0]
    telemetry = ROOT / "live-nvml-summary.json"

    def sample():
        raw = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.used,memory.total,driver_version",
                "--format=csv,noheader,nounits",
            ],
            text=True,
            timeout=5,
        )
        lines = [line.split(",") for line in raw.strip().splitlines()]
        if len(lines) != 2 or any("T4" not in line[1] for line in lines):
            raise RuntimeError("Expected exactly two allocated T4s; no hardware substitution")
        now = time.time()
        with (ROOT / "nvml.jsonl").open("a") as stream:
            stream.write(json.dumps({"epoch": now, "csv": raw}) + "\n")
        for line in lines:
            index, used = int(line[0]), float(line[2]) / 1024
            peaks[index] = max(peaks[index], used)
            counts[index] += 1
            if used > 12.5:
                raise RuntimeError("Allocated-card sampled memory exceeds 12.5 GiB")
        write(
            telemetry,
            {
                "allocation_start_epoch": ADMISSION["allocation_start_epoch"],
                "last_sample_epoch": now,
                "peak_gib_per_allocated_device": peaks,
                "samples_per_allocated_device": counts,
            },
        )
        return raw

    try:
        receipt["initial_devices"] = sample()
        if ROOT.joinpath("probe-runtime").exists():
            raise RuntimeError("Runtime destination already exists; no overwrite")
        archives = list(Path("/kaggle/input").rglob("probe-runtime.tar.gz"))
        if len(archives) != 1:
            raise RuntimeError("Expected one staged environment archive")
        archive = archives[0]
        with archive.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != "d3751604772259d1419065574843f3291d7c4b3bc879621de394789d1eeec8d9":
            raise RuntimeError("Staged environment provenance mismatch")
        receipt["environment_archive_sha256"] = digest
        start = time.time()
        subprocess.run(["tar", "-xzf", str(archive), "-C", str(ROOT)], check=True)
        receipt["restore_seconds"] = time.time() - start
        size = sum(p.stat().st_size for p in (ROOT / "probe-runtime").rglob("*") if p.is_file())
        receipt["runtime_bytes"] = size
        if size > 12 * 2**30:
            raise RuntimeError("Approved unpacked environment disk bound exceeded")
        data = base64.b64decode(PAYLOAD)
        if hashlib.sha256(data).hexdigest() != PAYLOAD_SHA256:
            raise RuntimeError("Submitted source payload mismatch")
        source = ROOT / "probe-source"
        source.mkdir()
        with zipfile.ZipFile(io.BytesIO(data)) as bundle:
            bundle.extractall(source)
        manifest = source / "checkpoint-manifest.json"
        admission = dict(ADMISSION, checkpoint_hash_manifest=str(manifest))
        write(ROOT / "admission.json", admission)
        sample()
        command = [
            str(ROOT / "probe-runtime/venv/bin/python"),
            "-u",
            "-m",
            "experiments.qwen3_baseline_readiness.run",
            "--approval",
            str(ROOT / "admission.json"),
            "--manifest",
            str(manifest),
            "--snapshot",
            str(
                next(
                    p.parent
                    for p in Path("/kaggle/input").rglob("tokenizer_config.json")
                    if p.parent.name == "pinned-metadata"
                )
            ),
            "--weights",
            "/kaggle/input/models/wowfattie/qwen3-4b-instruct-2507/transformers/default/1",
            "--output",
            str(ROOT / "probe-output"),
            "--telemetry",
            str(telemetry),
        ]
        receipt["runner_command"] = command
        receipt["runner_start_epoch"] = time.time()
        receipt["runner_invocations"] = 1
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES="0",
            PYTHONUNBUFFERED="1",
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            HF_DATASETS_OFFLINE="1",
        )
        with (ROOT / "runner.log").open("w") as log:
            child = subprocess.Popen(
                command, cwd=source, env=env, stdout=log, stderr=subprocess.STDOUT
            )
            while child.poll() is None:
                sample()
                if time.time() >= ADMISSION["allocation_start_epoch"] + 3000:
                    raise RuntimeError("Native-timeout-aligned early work stop")
                time.sleep(1)
            receipt["runner_returncode"] = child.returncode
        sample()
        if child.returncode:
            raise RuntimeError(f"Frozen runner stopped with exit {child.returncode}; no retry")
        receipt["status"] = "RUNNER_COMPLETE_PENDING_EXTERNAL_RELEASE"
    except BaseException as exc:
        receipt["status"] = "STOPPED_NO_RETRY"
        receipt["error"] = f"{type(exc).__name__}: {exc}"
        receipt["traceback"] = traceback.format_exc()
        if child is not None and child.poll() is None:
            child.kill()
            child.wait(timeout=15)
        print(receipt["traceback"], flush=True)
        raise
    finally:
        runtime = ROOT / "probe-runtime"
        if runtime.exists():
            shutil.rmtree(runtime)
        receipt["bootstrap_end_epoch"] = time.time()
        receipt["peak_gib_per_allocated_device"] = peaks
        receipt["samples_per_allocated_device"] = counts
        write(ROOT / "execution-receipt.json", receipt)
        print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
