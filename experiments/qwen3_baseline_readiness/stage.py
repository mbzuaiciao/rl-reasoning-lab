"""Authorized CPU-only hosted-weight verification; never downloads weight content."""

import base64
import hashlib
import io
import json
import os
import shutil
import subprocess
import time
import urllib.request
import zipfile
from pathlib import Path

PAYLOAD = None  # Small source/config ZIP embedded in the submitted copy only.
PAYLOAD_SHA256 = None
WORK = Path("/kaggle/working")
ARCHIVE_SHA = "d3751604772259d1419065574843f3291d7c4b3bc879621de394789d1eeec8d9"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    started = time.time()
    report = {
        "status": "BLOCKED",
        "gpu_requested": False,
        "model_inference": False,
        "dependency_installations": 0,
        "weight_downloads": 0,
        "started_epoch": started,
    }
    runtime = WORK / "probe-runtime"
    try:
        os.environ.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="2")
        if shutil.which("nvidia-smi"):
            devices = subprocess.run(
                ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            if devices.returncode == 0 and devices.stdout.strip():
                raise RuntimeError("CPU-only authorization: accelerator detected")
        data = base64.b64decode(PAYLOAD)
        if hashlib.sha256(data).hexdigest() != PAYLOAD_SHA256:
            raise RuntimeError("Source payload mismatch")
        source = WORK / "source"
        source.mkdir()
        with zipfile.ZipFile(io.BytesIO(data)) as bundle:
            bundle.extractall(source)
        meta = json.loads(
            (source / "experiments/qwen3_baseline_readiness/upstream_metadata.json").read_text()
        )
        inventory = {f["rfilename"]: f for f in meta["siblings"]}
        weights = [n for n in inventory if n.endswith(".safetensors")]
        roots = [p.parent for p in Path("/kaggle/input").rglob(weights[0])]
        if len(roots) != 1:
            raise RuntimeError("Expected one mounted hosted checkpoint")
        hosted = roots[0]
        report["hosted_root"] = str(hosted)
        report["weights"] = {}
        for name in weights:
            p = hosted / name
            observed = sha(p)
            report["weights"][name] = {
                "path": str(p),
                "bytes": p.stat().st_size,
                "sha256": observed,
                "expected_sha256": inventory[name]["lfs"]["sha256"],
            }
            if (
                p.stat().st_size != inventory[name]["size"]
                or observed != inventory[name]["lfs"]["sha256"]
            ):
                raise RuntimeError("Hosted weight mismatch; STOP, no full-checkpoint fallback")
        report["weight_verification_seconds"] = time.time() - started
        snapshot = WORK / "pinned-metadata"
        snapshot.mkdir()
        files = {n: dict(v, source="hosted_read_only") for n, v in report["weights"].items()}
        names = [
            "config.json",
            "generation_config.json",
            "tokenizer_config.json",
            "tokenizer.json",
            "merges.txt",
            "vocab.json",
            "model.safetensors.index.json",
        ]
        for name in names:
            entry = inventory[name]

            def identity(content):
                if len(content) != entry["size"]:
                    return False
                if "lfs" in entry:
                    return hashlib.sha256(content).hexdigest() == entry["lfs"]["sha256"]
                return (
                    hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
                    == entry["blobId"]
                )

            content = (hosted / name).read_bytes() if (hosted / name).is_file() else b""
            origin = str(hosted / name)
            prior_sha = hashlib.sha256(content).hexdigest()
            if not identity(content):
                origin = f"https://huggingface.co/{meta['model']}/resolve/{meta['revision']}/{name}"
                with urllib.request.urlopen(origin, timeout=90) as response:
                    content = response.read(entry["size"] + 1)
                if not identity(content):
                    raise RuntimeError(f"Pinned metadata identity mismatch: {name}")
            p = snapshot / name
            p.write_bytes(content)
            files[name] = {
                "path": str(p),
                "bytes": len(content),
                "sha256": sha(p),
                "source": origin,
                "hosted_sha256": prior_sha,
                "upstream_blob_id": entry["blobId"],
            }
        manifest = {
            "model": meta["model"],
            "revision": meta["revision"],
            "files": files,
            "weight_storage": "existing read-only hosted mount; no weights copied/exported",
        }
        (WORK / "checkpoint-manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        archives = list(Path("/kaggle/input").rglob("probe-runtime.tar.gz"))
        if len(archives) != 1 or sha(archives[0]) != ARCHIVE_SHA or runtime.exists():
            raise RuntimeError("Existing validated runtime archive unavailable/mismatched")
        report["environment_archive_sha256"] = ARCHIVE_SHA
        restore_start = time.time()
        subprocess.run(["tar", "-xzf", str(archives[0]), "-C", str(WORK)], check=True, timeout=300)
        report["restore_seconds"] = time.time() - restore_start
        cmd = [
            str(runtime / "venv/bin/python"),
            "-m",
            "experiments.qwen3_baseline_readiness.cpu_check",
            "--snapshot",
            str(snapshot),
            "--weights",
            str(hosted),
            "--output",
            str(WORK / "cpu-compatibility.json"),
        ]
        env = dict(
            os.environ, HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", PYTHONDONTWRITEBYTECODE="1"
        )
        with (WORK / "cpu-check.log").open("w") as log:
            subprocess.run(
                cmd,
                cwd=source,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=900,
            )
        report["status"] = "CPU_CHECKPOINT_AND_TOKENIZER_VERIFIED_NO_INFERENCE"
    except Exception as exc:
        report["error"] = f"{type(exc).__name__}: {exc}"
        raise
    finally:
        if runtime.exists():
            shutil.rmtree(runtime)  # Export compact artifacts, not the restored 7-GB environment.
        report["finished_epoch"] = time.time()
        report["elapsed_seconds"] = time.time() - started
        (WORK / "staging-receipt.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
