"""Read-only verification of the preserved original freeze and its scorer-only amendment."""

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
SCORER = "experiments/fisher_r1_phase2_v1/scoring.py"
ORIGINAL_FREEZE_SHA256 = "9c0edc2670adc3296385d4e35075b595b353356e0d6ddf3f60e80c19f9bb2139"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def safe_path(name):
    path = (ROOT / name).resolve()
    require(path.is_relative_to(ROOT), "Manifest path outside worktree")
    return path


def verify():
    amendment = json.loads((HERE / "amendment.json").read_text())
    parent_path = safe_path(amendment["parent_freeze"]["path"])
    require(
        digest(parent_path) == amendment["parent_freeze"]["sha256"] == ORIGINAL_FREEZE_SHA256,
        "Original freeze changed",
    )
    original = json.loads(parent_path.read_text())
    require(
        amendment["version"] == "1.0.1" and amendment["scientific_protocol_version"] == "1.0.0",
        "Unexpected amendment/protocol version",
    )
    require(
        set(amendment["overrides"]) == {SCORER}, "Only the scorer may override the original freeze"
    )
    patch = amendment["overrides"][SCORER]
    expected = original["files_sha256"][SCORER]
    require(
        digest(safe_path(patch["original_snapshot"])) == patch["original_sha256"] == expected,
        "Original scorer snapshot does not reconstruct the original freeze",
    )
    for name, old_hash in original["files_sha256"].items():
        expected_hash = patch["amended_sha256"] if name == SCORER else old_hash
        require(digest(safe_path(name)) == expected_hash, "Amended integrity: " + name)
    for name, expected_hash in amendment["files_sha256"].items():
        require(digest(safe_path(name)) == expected_hash, "Amendment artifact: " + name)
    require(
        amendment["model_visible_files"] == original["model_visible_files"],
        "Input allowlist changed",
    )
    require(amendment["runtime_authorized"] is False, "Runtime authorization changed")
    return {
        "original_freeze_sha256": ORIGINAL_FREEZE_SHA256,
        "original_files_verified_with_archived_scorer": len(original["files_sha256"]),
        "amended_parent_files_verified": len(original["files_sha256"]),
        "amendment_files_verified": len(amendment["files_sha256"]),
        "amendment_sha256": digest(HERE / "amendment.json"),
        "runtime_authorized": False,
    }


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
