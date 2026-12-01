"""Fixed 16-prompt probe helpers; CPU validation never imports a training library."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from experiments.statistical_verifier.verifier import (
    Reference,
    Summary,
    evaluate,
    outcome_reward,
    reference,
)

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE / "config.json").read_text())
OPERATIONS = json.loads((HERE / "operational_amendment.json").read_text())
CONFIG["limits"]["device_gpu_seconds"] = OPERATIONS["device_gpu_seconds"]
SYSTEM = (
    "Return exactly one JSON object, without prose or code fences, with exactly these fields: "
    "test, effect, se, statistic, p, decision. test must be pooled_t or paired_t; decision must "
    "be reject or fail_to_reject. Report effect, se and statistic to exactly four decimal "
    "places and p to exactly six decimal places (equivalent scientific notation allowed). "
    "Effect is X minus Y. Use a two-sided test of zero mean difference at alpha=0.05. "
    "Treat the supplied sample summaries as exact. Do not use tools."
)


def messages(item):
    s = item["summary"]
    if s["design"] == "paired_gaussian":
        description = (
            "The same subjects have measurements X and Y. Subjects are independent; "
            "within-subject measurements are jointly Gaussian with nonsingular covariance. "
            f"There are {s['nx']} complete pairs; the sample correlation is {s['rho']}. "
        )
    else:
        description = (
            "X and Y are independent iid Gaussian samples with a common unknown population "
            f"variance. Sample sizes are n_X={s['nx']} and n_Y={s['ny']}. "
        )
    text = (
        description + f"Sample mean X={s['mean_x']}, sample SD X={s['sd_x']}; "
        f"sample mean Y={s['mean_y']}, sample SD Y={s['sd_y']}. "
        "Assess the zero difference in population means, oriented X minus Y."
    )
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": text}]


def load_bank():
    items = json.loads((HERE / "development.json").read_text())["items"]
    if len(items) != 16 or len({x["id"] for x in items}) != 16:
        raise ValueError("Exactly sixteen unique development prompts required")
    cells = Counter()
    for item in items:
        s = Summary(**item["summary"])
        r = reference(s)
        computed, frozen = asdict(r), item["reference"]
        # Use the established R qualification tolerance, not bitwise float identity.
        # Method, degrees of freedom and the unrounded-p decision remain exact.
        if computed.keys() != frozen.keys() or any(
            not math.isclose(value, frozen[key], rel_tol=0.0, abs_tol=1e-8)
            if key in ("effect", "se", "statistic", "p")
            else value != frozen[key]
            for key, value in computed.items()
        ):
            raise ValueError("Reference drift; stop for review")
        # Conservative interpolation envelope of PR #48's per-method fixtures.
        qualified = json.loads((HERE.parent / "statistical_verifier/fixtures.json").read_text())[
            "fixtures"
        ]
        subset = [x["summary"] for x in qualified if x["summary"]["design"] == s.design]
        for key in ("nx", "ny", "mean_x", "mean_y", "sd_x", "sd_y"):
            if not min(x[key] for x in subset) <= getattr(s, key) <= max(x[key] for x in subset):
                raise ValueError(f"Outside qualified interpolation envelope: {key}")
        if s.rho is not None and not min(x["rho"] for x in subset) <= s.rho <= max(
            x["rho"] for x in subset
        ):
            raise ValueError("Outside qualified correlation envelope")
        if not (0.005 <= r.p <= 0.04 or 0.06 <= r.p <= 0.50):
            raise ValueError("Outside memo p-range")
        cells[item["stage"], r.test, r.decision] += 1
    if len(cells) != 8 or set(cells.values()) != {2}:
        raise ValueError("Each stage needs two prompts per method/decision cell")
    return items


def admission_errors(admission, now):
    """Fail closed: caller supplies real allocation/monitoring evidence after approval."""
    errors = []
    for key in (
        "investigator_approved",
        "free_only",
        "active_monitoring",
        "paid_scaling_disabled",
        "environment_verified",
        "checkpoint_verified",
        "native_prompt_lengths_verified",
    ):
        if admission.get(key) is not True:
            errors.append(key)
    for key in ("approval_record", "monitoring_record", "checkpoint_hash_manifest"):
        if not admission.get(key):
            errors.append(key)
    devices = admission.get("allocated_device_count")
    start = admission.get("allocation_start_epoch")
    quota = admission.get("current_free_device_gpu_hours")
    checked = admission.get("quota_checked_epoch")
    cancellation = admission.get("cancel_after_submission_seconds")

    def numeric(x):
        return type(x) in (int, float) and math.isfinite(x)

    if type(devices) is not int or devices not in (1, 2):
        errors.append("allocated_device_count")
    if not numeric(quota) or quota < OPERATIONS["minimum_free_device_gpu_hours"]:
        errors.append("free quota >=2 device-hours")
    if not numeric(checked) or not 0 <= now - checked <= 300:
        errors.append("fresh quota check")
    if not numeric(start) or not 0 <= now - start:
        errors.append("allocation start")
    if (
        not numeric(cancellation)
        or not 0 < cancellation <= OPERATIONS["cancel_after_submission_seconds"]
    ):
        errors.append("early monitored cancellation deadline")
    if OPERATIONS.get("execution_authorized") is not True:
        errors.append("operational execution authorization")
    forecast = admission.get("remaining_forecast_seconds", {})
    phases = [forecast.get(k) for k in ("load", "diagnostic", "train", "save_reload")]
    if any(not numeric(v) or v <= 0 for v in phases):
        errors.append("complete remaining forecast")
    elif type(devices) is int and devices in (1, 2) and numeric(start):
        if now - start + 1.25 * sum(phases) + 120 > OPERATIONS["device_gpu_seconds"] / devices:
            errors.append("forecast exceeds cap including contingency/shutdown")
    return errors


def check_deadline(admission, now):
    """Cooperative work cutoff only; cannot guarantee platform resource release."""
    if (
        now
        >= admission["allocation_start_epoch"]
        + OPERATIONS["device_gpu_seconds"] / admission["allocated_device_count"]
        - 120
    ):
        raise RuntimeError("Work deadline reached; external controller must release allocation")


def saturated(batches):
    return len(batches) >= 2 and all(
        sum(not g["mixed"] for g in b) / len(b) > 0.9 for b in batches[-2:]
    )


def validate_cpu():
    """Recheck retained, independently executed R outputs and policy-only prompts."""
    items = load_bank()
    freeze = json.loads((HERE / "freeze.json").read_text())
    if (
        hashlib.sha256((HERE / "freeze.json").read_bytes()).hexdigest()
        != OPERATIONS["base_freeze_sha256"]
    ):
        raise ValueError("Original freeze changed")
    for name, expected in freeze["sha256"].items():
        expected = OPERATIONS["amended_source_sha256"].get(name, expected)
        if hashlib.sha256((HERE / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Prepared input/source drift: {name}")
    verified = HERE.parent / "statistical_verifier"
    qualified = json.loads((verified / "qualification/comparison.json").read_text())
    for key, path in (
        ("verifier_sha256", verified / "verifier.py"),
        ("contract_sha256", verified / "contract.json"),
    ):
        if hashlib.sha256(path.read_bytes()).hexdigest() != qualified[key]:
            raise ValueError("Qualified verifier/contract changed")
    if json.loads((HERE / "prompts.json").read_text()) != [messages(x) for x in items]:
        raise ValueError("Rendered prompt drift")
    runtime = json.loads((HERE / "cpu_validation/runtime.json").read_text())
    for key, path in (
        ("development_sha256", HERE / "development.json"),
        ("bridge_sha256", HERE / "check_development.mjs"),
        ("reference_sha256", HERE / "cpu_validation/development_r.tsv"),
    ):
        if hashlib.sha256(path.read_bytes()).hexdigest() != runtime[key]:
            raise ValueError("Development R provenance drift")
    with (HERE / "cpu_validation/development_r.tsv").open() as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    if len(rows) != 16 or {r["id"] for r in rows} != {x["id"] for x in items}:
        raise ValueError("Incomplete independent R coverage")
    by_id = {r["id"]: r for r in rows}
    errors = []
    for item in items:
        row = by_id[item["id"]]
        for key, value in item["summary"].items():
            if key != "design" and value is not None:
                errors.append(abs(float(row[key]) - value))
        for key in ("effect", "se", "statistic", "df", "p"):
            errors.append(abs(float(row[key]) - item["reference"][key]))
        if row["decision"] != item["reference"]["decision"]:
            raise ValueError("STOP: independent R decision disagreement")
    if any(not math.isfinite(e) or e > 1e-8 for e in errors):
        raise ValueError("STOP: independent R numerical disagreement")
    return {
        "status": "CPU_PREPARATION_ONLY",
        "prompts": 16,
        "max_R_error": max(errors),
        "train_completions": 32,
        "diagnostic_completions": 32,
        "max_updates": 2,
        "native_token_lengths": "UNVERIFIED",
        "execution": "BLOCKED pending separate approval/admission",
    }


class Records:
    """Exactly four completions per fixed prompt; no resampling or partial groups."""

    def __init__(self, items):
        self.items = {x["id"]: x for x in items}
        self.rows = []
        self.groups = []

    def add(self, ids, texts, token_ids, eos_id, stage):
        if not (len(ids) == len(texts) == len(token_ids)) or len(ids) % 4:
            raise ValueError("Unaligned complete groups")
        if len(self.rows) + len(ids) > 64:
            raise ValueError("Completion cap")
        seen = {x["id"] for x in self.groups}
        batch_groups = []
        rewards = []
        for offset in range(0, len(ids), 4):
            block = ids[offset : offset + 4]
            if len(set(block)) != 1 or block[0] in seen:
                raise ValueError("Repeated, ungrouped or resampled prompt")
            key = block[0]
            item = self.items[key]
            if item["stage"] != stage:
                raise ValueError("Wrong stage")
            seen.add(key)
            group_rewards = []
            for index in range(offset, offset + 4):
                tokens = token_ids[index]
                if not tokens or len(tokens) > 192:
                    raise ValueError("Token cap or empty generation")
                score = evaluate(
                    texts[index], Reference(**item["reference"]), truncated=eos_id not in tokens
                )
                reward = outcome_reward(texts[index], Reference(**item["reference"]))
                if score["D"] != reward:
                    raise ValueError("Reward/evaluation mismatch")
                group_rewards.append(reward)
                self.rows.append(
                    {
                        "id": key,
                        "stage": stage,
                        "text": texts[index],
                        "tokens": len(tokens),
                        **score,
                    }
                )
            mean = sum(group_rewards) / 4
            group = {
                "id": key,
                "stage": stage,
                "mixed": 0 < mean < 1,
                "advantages": [r - mean for r in group_rewards],
            }
            self.groups.append(group)
            batch_groups.append(group)
            rewards.extend(group_rewards)
        if sum(x["tokens"] for x in self.rows) > 12288:
            raise ValueError("Total token cap")
        return rewards, batch_groups

    def result(self, *, updates, finite, changed, reloaded, nvml_peak_gib):
        n = len(self.rows)
        complete = n == 64 and len(self.groups) == 16
        rates = {
            key: sum(x[key] for x in self.rows) / n if n else None
            for key in ("D", "E", "F", "truncated")
        }
        mixed = sum(g["mixed"] for g in self.groups) / len(self.groups) if self.groups else None
        gates = {
            "complete": complete,
            "two_updates": updates == 2,
            "finite_loss_gradients": finite is True,
            "adapter_changed": changed is True,
            "adapter_reloaded": reloaded is True,
            "nvml_peak": type(nvml_peak_gib) in (int, float)
            and math.isfinite(nvml_peak_gib)
            and 0 < nvml_peak_gib <= 12.5,
            "format": n > 0 and rates["F"] >= 0.9,
            "truncation": n > 0 and rates["truncated"] <= 0.05,
            "D": n > 0 and 0.2 <= rates["D"] <= 0.9,
            "E": n > 0 and 0.1 <= rates["E"] <= 0.9,
            "mixed": mixed is not None and mixed >= 0.25,
        }
        return {
            "status": "PASS" if all(gates.values()) else "NOT_ESTABLISHED",
            "planned_completions": 64,
            "observed_completions": n,
            "observed_groups": len(self.groups),
            "rates_observed": rates,
            "mixed_fraction_observed": mixed,
            "by_stage": {
                stage: {
                    "planned": 32,
                    "observed": sum(x["stage"] == stage for x in self.rows),
                    "success_counts": {
                        key: sum(x[key] for x in self.rows if x["stage"] == stage)
                        for key in ("D", "E", "F", "truncated")
                    },
                }
                for stage in ("diagnostic", "train")
            },
            "gates": gates,
            "interpretation": "Technical/reward gates only; no scientific result or escalation",
        }


if __name__ == "__main__":
    print(json.dumps(validate_cpu(), indent=2))
