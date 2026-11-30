"""One approved CPU-only environment assembly; standard venv/pip/tar, no model execution."""

import hashlib
import json
import os
import resource
import shutil
import subprocess
import tarfile
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
from email.parser import BytesParser
from pathlib import Path

WORK = Path("/kaggle/working")
SCRATCH = Path("/tmp/outcome-probe-staging")
PREFIX = WORK / "probe-runtime"
GIB = 1024**3
PYTHON_URL = "https://github.com/astral-sh/python-build-standalone/releases/download/20260211/cpython-3.11.14%2B20260211-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz"
PYTHON_SHA = "1fb6a89daa750f7eff00eb65d901c3c236713812eb9c8c7e07ecdfcd78203c8e"
BASE = "https://raw.githubusercontent.com/mbzuaiciao/rl-reasoning-lab/f6989d9a9c9335a5abb0a9806aec4f11f8ea58bf/experiments/outcome_probe/"
INPUTS = {
    "config.json": "efcb36113e7e4908bf22ec7592cb6733087a16098e35cbe6a74db104f0ec5433",
    "prompts.json": "cd57122a6685e9b4b72d96268cc835d28d7e1cf31a8617921aae685768db67a8",
}
report = {
    "status": "PREPARING",
    "gpu_requested": False,
    "model_inference": False,
    "optimizer_updates": 0,
    "started_utc": datetime.now(UTC).isoformat(),
    "phases_seconds": {},
}
start = time.monotonic()
os.environ.update(
    CUDA_VISIBLE_DEVICES="",
    PYTHONDONTWRITEBYTECODE="1",
    OMP_NUM_THREADS="2",
    OPENBLAS_NUM_THREADS="2",
    PIP_DISABLE_PIP_VERSION_CHECK="1",
)


def size(root):
    return (
        sum(p.stat().st_size for p in root.rglob("*") if p.is_file() and not p.is_symlink())
        if root.exists()
        else 0
    )


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save():
    report["elapsed_seconds"] = time.monotonic() - start
    (WORK / "environment-receipt.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {
                k: v
                for k, v in report.items()
                if k not in ("wheels", "compatibility", "restored_compatibility")
            }
        ),
        flush=True,
    )


def bounds():
    working, scratch = size(WORK), size(SCRATCH)
    report["max_observed_working_bytes"] = max(report.get("max_observed_working_bytes", 0), working)
    report["max_observed_scratch_bytes"] = max(report.get("max_observed_scratch_bytes", 0), scratch)
    if working > 18 * GIB or scratch > 6 * GIB:
        raise RuntimeError("Approved 18 GiB working / 6 GiB scratch bound exceeded")


def run(name, cmd, timeout=1200, max_file=None):
    bounds()
    t = time.monotonic()

    def limit():
        resource.setrlimit(resource.RLIMIT_FSIZE, (max_file, max_file))

    with (WORK / f"{name}.log").open("w") as log:
        result = subprocess.run(
            cmd,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=timeout,
            preexec_fn=limit if max_file else None,
        )
    report["phases_seconds"][name] = time.monotonic() - t
    bounds()
    save()
    if result.returncode:
        raise RuntimeError(f"{name} failed ({result.returncode}); inspect {name}.log")


def main():
    if shutil.which("nvidia-smi"):
        check = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
        )
        if check.returncode == 0 and check.stdout.strip():
            raise RuntimeError("Refusing staging on an accelerator allocation")
    receipts = list(Path("/kaggle/input").rglob("checkpoint-receipt.json"))
    if len(receipts) != 1:
        raise RuntimeError("Exactly one completed checkpoint receipt required")
    receipt = json.loads(receipts[0].read_text())
    if receipt["status"] != "CHECKPOINT_IDENTITY_VERIFIED_CPU_ONLY":
        raise RuntimeError("Checkpoint stage did not pass")
    report["checkpoint_receipt_sha256"] = sha(receipts[0])
    manifests = list(Path("/kaggle/input").rglob("checkpoint-manifest.json"))
    if len(manifests) != 1:
        raise RuntimeError("Missing pinned checkpoint manifest")
    manifest = json.loads(manifests[0].read_text())
    roots = [
        p.parent
        for p in Path("/kaggle/input").rglob("model.safetensors")
        if p.stat().st_size == 3087467144
    ]
    root = None
    for candidate in roots:
        if all(
            (candidate / name).is_file() and sha(candidate / name) == digest
            for name, digest in manifest["sha256"].items()
        ):
            root = candidate
            break
    if root is None:
        raise RuntimeError("Attached checkpoint bytes do not match verified manifest")
    report["checkpoint_path"] = str(root)
    SCRATCH.mkdir()
    inputs = WORK / "source-inputs"
    inputs.mkdir()
    for name, digest in INPUTS.items():
        data = urllib.request.urlopen(BASE + name, timeout=60).read()
        if hashlib.sha256(data).hexdigest() != digest:
            raise RuntimeError("Frozen source input changed")
        (inputs / name).write_bytes(data)
    cfg = json.loads((inputs / "config.json").read_text())
    (WORK / "direct-pins.txt").write_text(
        "\n".join(f"{k}=={v}" for k, v in cfg["packages"].items()) + "\n"
    )
    python_archive = SCRATCH / "python.tar.gz"
    urllib.request.urlretrieve(PYTHON_URL, python_archive)
    if sha(python_archive) != PYTHON_SHA:
        raise RuntimeError("Python artifact digest mismatch")
    report["python_artifact"] = {
        "url": PYTHON_URL,
        "sha256": PYTHON_SHA,
        "bytes": python_archive.stat().st_size,
    }
    PREFIX.mkdir()
    with tarfile.open(python_archive) as archive:
        archive.extractall(PREFIX, filter="data")
    bootstrap = PREFIX / "python/bin/python3.11"
    run("venv", [str(bootstrap), "-m", "venv", "--copies", str(PREFIX / "venv")])
    python = PREFIX / "venv/bin/python"
    wheels = SCRATCH / "wheels"
    wheels.mkdir()
    pip = [str(python), "-m", "pip", "--isolated"]
    run(
        "download",
        pip
        + [
            "download",
            "--no-cache-dir",
            "--only-binary=:all:",
            "--index-url",
            "https://pypi.org/simple",
            "--dest",
            str(wheels),
            "-r",
            str(WORK / "direct-pins.txt"),
        ],
        timeout=1500,
        max_file=2 * GIB,
    )
    expanded = sum(
        sum(z.file_size for z in zipfile.ZipFile(path).infolist()) for path in wheels.glob("*.whl")
    )
    if (
        expanded * 1.1 + size(PREFIX) > 12 * GIB
        or shutil.disk_usage(WORK).free < expanded * 1.1 + 6 * GIB
    ):
        raise RuntimeError("Wheel expansion cannot fit approved runtime/archive disk limits")

    def wheel_record(path):
        with zipfile.ZipFile(path) as archive:
            meta = BytesParser().parsebytes(
                archive.read(
                    next(n for n in archive.namelist() if n.endswith(".dist-info/METADATA"))
                )
            )
        remote = json.load(
            urllib.request.urlopen(
                f"https://pypi.org/pypi/{meta['Name']}/{meta['Version']}/json", timeout=60
            )
        )
        record = next(x for x in remote["urls"] if x["filename"] == path.name)
        if sha(path) != record["digests"]["sha256"] or path.stat().st_size != record["size"]:
            raise RuntimeError("Wheel release provenance mismatch")
        return {
            "name": meta["Name"],
            "version": meta["Version"],
            "file": path.name,
            "url": record["url"],
            "sha256": record["digests"]["sha256"],
            "bytes": record["size"],
        }

    with ThreadPoolExecutor(max_workers=4) as pool:
        report["wheels"] = sorted(
            pool.map(wheel_record, wheels.glob("*.whl")), key=lambda x: x["name"].lower()
        )
    report["wheel_bytes"] = sum(x["bytes"] for x in report["wheels"])
    report["wheel_expanded_bytes"] = expanded
    (WORK / "wheel-manifest.json").write_text(json.dumps(report["wheels"], indent=2) + "\n")
    (WORK / "requirements-lock.txt").write_text(
        "\n".join(
            f"{x['name']}=={x['version']} --hash=sha256:{x['sha256']}" for x in report["wheels"]
        )
        + "\n"
    )
    run(
        "install",
        pip
        + [
            "install",
            "--no-index",
            "--find-links",
            str(wheels),
            "--no-cache-dir",
            "--no-compile",
            "--require-hashes",
            "-r",
            str(WORK / "requirements-lock.txt"),
        ],
        timeout=1500,
    )
    run("pip-check", pip + ["check"])
    helper = WORK / "compatibility_check.py"
    helper.write_text(COMPATIBILITY_SOURCE)
    args = [str(python), str(helper), str(inputs), str(root)]
    run("compatibility", args + [str(WORK / "compatibility.json"), "cast"], timeout=900)
    report["compatibility"] = json.loads((WORK / "compatibility.json").read_text())
    report["runtime_unpacked_bytes"] = size(PREFIX)
    if report["runtime_unpacked_bytes"] > 12 * GIB:
        raise RuntimeError("Installed runtime exceeds 12 GiB")
    bundle = WORK / "probe-runtime.tar.gz"
    run("archive", ["tar", "-czf", str(bundle), "-C", str(WORK), "probe-runtime"], max_file=5 * GIB)
    report["environment_archive"] = {
        "bytes": bundle.stat().st_size,
        "sha256": sha(bundle),
        "restore_prefix": str(PREFIX),
    }
    shutil.rmtree(PREFIX)
    run("restore", ["tar", "-xzf", str(bundle), "-C", str(WORK)])
    run("restored-imports", args + [str(WORK / "restored-compatibility.json")], timeout=600)
    restored = json.loads((WORK / "restored-compatibility.json").read_text())
    if any(
        restored[k] != report["compatibility"][k]
        for k in ("packages", "tokenizer", "python", "supported_trainer_arguments")
    ):
        raise RuntimeError("Restored environment differs")
    report["restored_compatibility"] = restored
    report["restore_verified"] = True
    shutil.rmtree(PREFIX)
    report["status"] = "CPU_ENVIRONMENT_STAGED_AND_VERIFIED"


COMPATIBILITY_SOURCE = r"""
import dataclasses,hashlib,importlib,importlib.metadata,json,platform,resource,sys
from pathlib import Path
inputs,checkpoint,out=map(Path,sys.argv[1:4])
cfg=json.loads((inputs/'config.json').read_text())
modules={name:importlib.import_module(name) for name in cfg['packages']}
packages={name:importlib.metadata.version(name) for name in cfg['packages']}
assert all(packages[n].split('+')[0]==v for n,v in cfg['packages'].items()),packages
assert sys.version_info[:3]==(3,11,14)
torch=modules['torch'];assert torch.version.cuda=='12.8'
assert not torch.cuda.is_available() and torch.cuda.device_count()==0
from transformers import AutoTokenizer
from trl import GRPOConfig,GRPOTrainer
from peft import LoraConfig
fields={f.name for f in dataclasses.fields(GRPOConfig)}
assert set(cfg['trainer'])<=fields
lora=LoraConfig(**cfg['lora']);assert lora.r==8 and lora.lora_alpha==16
tokenizer=AutoTokenizer.from_pretrained(checkpoint,local_files_only=True,trust_remote_code=False,padding_side='left')
prompts=json.loads((inputs/'prompts.json').read_text())
rendered=[tokenizer.apply_chat_template(p,tokenize=False,add_generation_prompt=True) for p in prompts]
lengths=[len(tokenizer(t,add_special_tokens=False)['input_ids']) for t in rendered]
assert len(lengths)==16 and max(lengths)<=1024
r={'python':platform.python_version(),'packages':packages,'torch_cuda':torch.version.cuda,
   'cuda_devices':torch.cuda.device_count(),'platform':platform.platform(),'libc':platform.libc_ver(),
   'supported_trainer_arguments':sorted(cfg['trainer']),
   'tokenizer':{'lengths':lengths,'max_length':max(lengths),'eos_id':tokenizer.eos_token_id,
                'pad_id':tokenizer.pad_token_id,'rendered_sha256':[hashlib.sha256(t.encode()).hexdigest() for t in rendered]},
   'no_model_forward_or_generation':True,'no_optimizer_or_training':True}
if len(sys.argv)>4:
 from safetensors import safe_open
 elements=bad_source=bad_cast=0
 maximum=0.
 for path in checkpoint.glob('*.safetensors'):
  with safe_open(str(path),framework='pt',device='cpu') as tensors:
   for key in tensors.keys():
    tensor=tensors.get_tensor(key).reshape(-1)
    for chunk in tensor.split(4000000):
     elements+=chunk.numel();bad_source+=int((~torch.isfinite(chunk)).sum())
     bad_cast+=int((~torch.isfinite(chunk.to(torch.float16))).sum())
     maximum=max(maximum,float(chunk.abs().max()))
    del tensor
 assert elements==1543714304 and bad_source==0 and bad_cast==0
 r['cpu_cast']={'elements':elements,'nonfinite_source':bad_source,'nonfinite_fp16':bad_cast,'max_source_abs':maximum}
r['peak_rss_bytes']=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024
out.write_text(json.dumps(r,indent=2)+'\n')
"""


if __name__ == "__main__":
    try:
        save()
        main()
    except Exception as exc:
        report.update(status="BLOCKED_CPU_ENVIRONMENT", error=f"{type(exc).__name__}: {exc}")
    finally:
        report["finished_utc"] = datetime.now(UTC).isoformat()
        bounds()
        save()
