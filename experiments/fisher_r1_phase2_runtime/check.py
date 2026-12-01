"""Read-only content/readiness checks; no statistical reference calculations."""

import json
import os

from .runtime import FROZEN, MODELS, file_sha, require, schedule, verify_frozen


def check():
    result = verify_frozen()
    protocol = json.loads((FROZEN / "protocol.json").read_text())
    require(protocol["models"]["fisher"] == MODELS["fisher"], "Fisher pin")
    require(protocol["models"]["qwen"] == MODELS["qwen"], "Qwen pin")
    plan = json.loads((FROZEN / "bank/private/execution-plan.json").read_text())
    slots = schedule(plan)
    index = json.loads((FROZEN / "bank/private/index.json").read_text())
    lookup = {t["task_id"]: t for t in index}
    for block in plan["blocks"]:
        require(
            [sum(lookup[t]["stratum"] == h for t in block["tasks"]) for h in range(6)]
            == [8, 4, 4, 8, 4, 4],
            "Balanced strata changed",
        )
    review = json.loads((FROZEN / "bank/private/review-plan.json").read_text())
    commitment = json.loads((FROZEN / "review-seed-commitment.json").read_text())
    private = FROZEN / "private-review"
    require(private.stat().st_mode & 0o777 == 0o700, "Private directory permissions")
    for name, digest in [
        ("seed.json", commitment["sha256"]),
        ("unblinding.json", review["mapping_sha256"]),
    ]:
        p = private / name
        require(
            not p.is_symlink() and p.stat().st_mode & 0o777 == 0o600, "Private artifact permissions"
        )
        require(file_sha(p) == digest, "Private artifact integrity")
    # Deliberately do not return seed, mapping contents or private hashes.
    result.update(
        slots=len(slots),
        blocks=4,
        balanced_strata=True,
        private_review_integrity=True,
        host=os.uname().sysname,
        linux_isolation_executed=False,
        model_or_gpu_checks_executed=False,
    )
    return result


if __name__ == "__main__":
    print(json.dumps(check(), indent=2))
