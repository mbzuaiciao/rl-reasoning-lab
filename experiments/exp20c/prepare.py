"""Build a deterministic local source bundle and reviewable transfer manifest.

No Kaggle API calls, credential reads, checkpoint copies, uploads or execution.
"""

import argparse
import gzip
import hashlib
import io
import json
import subprocess
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def build(snapshot):
    freeze = json.loads((HERE / "source_freeze.json").read_text())
    for name, expected in freeze.items():
        content = (ROOT / name).read_bytes()
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(f"Source freeze mismatch: {name}")
        if subprocess.check_output(["git", "show", f"HEAD:{name}"], cwd=ROOT) != content:
            raise ValueError(f"Source not committed: {name}")
    archive = HERE / "source_bundle.tar.gz"
    with archive.open("xb") as raw:
        with gzip.GzipFile(fileobj=raw, filename="", mode="wb", mtime=0) as compressed:
            with tarfile.open(fileobj=compressed, mode="w") as packed:
                for name in sorted([*freeze, "experiments/exp20c/source_freeze.json"]):
                    content = (ROOT / name).read_bytes()
                    info = tarfile.TarInfo(name)
                    info.size = len(content)
                    info.mode = 0o644
                    packed.addfile(info, io.BytesIO(content))
    model = json.loads((ROOT / "experiments/exp20/model_manifest.json").read_text())
    files = {}
    for name, pin in model["files"].items():
        path = snapshot / name
        if path.stat().st_size != pin["bytes"] or digest(path) != pin["sha256"]:
            raise ValueError(f"Checkpoint mismatch: {name}")
        files["checkpoint/" + name] = dict(bytes=pin["bytes"], sha256=pin["sha256"])
    files["source_bundle.tar.gz"] = dict(bytes=archive.stat().st_size, sha256=digest(archive))
    manifest = dict(
        destination="chingchao/exp20c-smollm3-a07cc9a",
        visibility="private",
        transfer_approved=False,
        files=files,
        total_bytes=sum(p["bytes"] for p in files.values()),
        source_commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
    )
    with (HERE / "transfer_manifest.json").open("x") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")
    print(
        json.dumps({"files": len(files), "total_bytes": manifest["total_bytes"], "uploaded": False})
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    build(parser.parse_args().snapshot)
