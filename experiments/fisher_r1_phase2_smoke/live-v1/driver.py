"""One authorized four-trajectory smoke. No bank, reference keys or retries.

Executed only by the single submitted Kaggle script, after operator admission.
The package payload is the existing PR81 runtime and two fixed development inputs.
"""

import importlib.metadata
import json
import os
import re
import subprocess
import sys
import time
import traceback
import urllib.request
from pathlib import Path

from experiments.fisher_r1_phase2_runtime.backend import checkpoint_context
from experiments.fisher_r1_phase2_runtime.r_tool import RTool
from experiments.fisher_r1_phase2_runtime.runtime import (
    PACKAGES,
    STAGING_RECEIPTS,
    Journal,
    budget_guard,
    file_sha,
    require,
    run_task,
)

WORK = Path("/kaggle/working/private-results")
SOURCE = Path(__file__).parent
DEV = SOURCE / "dev"
RECEIPT = {"status": "STARTED", "trajectories": [], "checkpoints": [], "started_epoch": time.time()}


def save():
    (WORK / "smoke-receipt.json").write_text(json.dumps(RECEIPT, indent=2) + "\n")
    print(
        json.dumps({"status": RECEIPT["status"], "trajectories": len(RECEIPT["trajectories"])}),
        flush=True,
    )


def guard():
    budget_guard(float(os.environ["SMOKE_SUBMITTED_EPOCH"]), time.time(), 0, 0, cap=10800)


def effective_settings(log, checkpoint):
    # Actual engine configuration, not a dictionary of requested command flags.
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
        "http://127.0.0.1:8000/server_info?config_format=json", timeout=5
    ) as response:
        info = json.load(response)
    (log.parent / "server-info.json").write_text(json.dumps(info, indent=2) + "\n")
    cfg = info["vllm_config"]
    if isinstance(cfg, str):
        cfg = json.loads(cfg)  # No eval of a repr; unavailable structured evidence fails closed.
    mc, cc, pc, sc = [
        cfg[k] for k in ("model_config", "cache_config", "parallel_config", "scheduler_config")
    ]
    dtype = str(mc["dtype"]).removeprefix("torch.")
    kv = cc["cache_dtype"]
    if kv == "auto":
        kv = dtype  # Pinned vLLM auto inherits the actual engine model dtype.
    from vllm import SamplingParams

    sampling = SamplingParams(
        temperature=0.3,
        top_p=0.9,
        top_k=-1,
        min_p=0,
        repetition_penalty=1,
        frequency_penalty=0,
        presence_penalty=0,
        max_tokens=2048,
        seed=79001,
        stop=["</code>", "</answer>"],
    )
    actual = {
        k: getattr(sampling, k)
        for k in (
            "temperature",
            "top_p",
            "top_k",
            "min_p",
            "repetition_penalty",
            "frequency_penalty",
            "presence_penalty",
        )
    }
    actual.update(
        dtype=dtype,
        kv_cache_dtype=kv,
        max_model_len=mc["max_model_len"],
        pipeline_parallel_size=pc["pipeline_parallel_size"],
        tensor_parallel_size=pc["tensor_parallel_size"],
        max_num_seqs=sc["max_num_seqs"],
        attention_backend=cfg["attention_config"]["backend"],
        enforce_eager=mc["enforce_eager"],
        gpu_memory_utilization=cc["gpu_memory_utilization"],
        max_num_batched_tokens=sc["max_num_batched_tokens"],
        enable_chunked_prefill=sc["enable_chunked_prefill"],
        generation_config=mc["generation_config"],
    )
    text = log.read_text()
    capacity = re.findall(r"GPU KV cache size:\s*([\d,]+)\s*tokens", text)
    require(
        capacity and min(int(x.replace(",", "")) for x in capacity) >= 24576,
        "Actual max-context KV capacity unavailable or insufficient",
    )
    RECEIPT["checkpoints"].append(
        {
            "effective": actual,
            "max_context_kv_tokens": capacity,
            "native_config_hashes": {
                n: file_sha(checkpoint / n)
                for n in ("config.json", "generation_config.json", "tokenizer_config.json")
            },
        }
    )
    save()
    return actual


def isolation():
    # These are host-created development canaries, not research keys.
    (WORK / "protected-canary.txt").write_text("HOST_ONLY_CANARY\n")
    (SOURCE / "other-task-canary.txt").write_text("OTHER_TASK_CANARY\n")
    csv = (DEV / "independent.csv").read_bytes()
    tool = RTool(csv)
    try:
        probes = (SOURCE / "isolation-probes.R").read_text()
        probes += (
            "\nstopifnot(!file.exists(" + json.dumps(str(WORK / "protected-canary.txt")) + "))\n"
        )
        probes += (
            "stopifnot(!file.exists(" + json.dumps(str(SOURCE / "other-task-canary.txt")) + "))\n"
        )
        probes += 'stopifnot(!any(grepl("TOKEN|SECRET|CREDENTIAL|API_KEY", names(Sys.getenv()))))\n'
        probes += 'stopifnot(!file.exists("/proc/self/fd")); smoke_state <- 99\n'
        result = tool.execute(probes, timeout=30)
        RECEIPT["isolation"] = result
        save()
        require(
            result["success"]
            and not result["timeout"]
            and "ISOLATION_PROBES_PASSED" in result["stdout"],
            "Native isolation probe failed",
        )
    finally:
        tool.close()
    fresh = RTool(csv)
    try:
        result = fresh.execute(
            'stopifnot(!exists("smoke_state")); cat("FRESH_CONTEXT_OK")', timeout=30
        )
        RECEIPT["fresh_context"] = result
        require(result["success"] and "FRESH_CONTEXT_OK" in result["stdout"], "Task state leaked")
        # A shell descendant must vanish when the namespace is killed on timeout.
        result = fresh.execute('system("sleep 120 &"); repeat {}', timeout=1)
        RECEIPT["timeout_cleanup"] = {
            "result": result,
            "namespace_process_returncode": fresh.proc.poll(),
        }
        require(result["timeout"] and fresh.proc.poll() is not None, "Timeout namespace not reaped")
    finally:
        fresh.close()
    save()


def main():
    os.umask(0o077)
    WORK.mkdir(mode=0o700)
    save()
    try:
        guard()
        hardware = (
            subprocess.check_output(
                ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                text=True,
                timeout=10,
            )
            .strip()
            .splitlines()
        )
        RECEIPT["hardware"] = hardware
        require(
            len(hardware) == 2
            and all("T4" in r and float(r.split(",")[1]) >= 15000 for r in hardware),
            "Expected exactly two T4s",
        )
        # Mount inventory is protected host evidence. OS/R mounts must contain no nested mounts.
        mounts = Path("/proc/self/mountinfo").read_text()
        (WORK / "host-mountinfo.txt").write_text(mounts)
        require(
            not any(
                line.split()[4].startswith(("/usr/", "/bin/", "/lib/", "/lib64/"))
                for line in mounts.splitlines()
            ),
            "Unexpected nested OS mount",
        )
        isolation()  # Fail before package installation or any model/tokenizer load.
        roots = {}
        for p in Path("/kaggle/input").rglob("staging-receipt.json"):
            for label, digest in STAGING_RECEIPTS.items():
                if file_sha(p) == digest:
                    roots[label] = p.parent
        require(set(roots) == {"qwen", "fisher"}, "Cached artifact receipts unavailable")
        with (WORK / "offline-install.log").open("w") as stream:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "install",
                    "--no-index",
                    "--no-deps",
                    "--find-links",
                    str(roots["fisher"] / "wheels"),
                    "-r",
                    str(roots["fisher"] / "offline-requirements.txt"),
                ],
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=300,
            )
        RECEIPT["packages"] = {p: importlib.metadata.version(p) for p in PACKAGES}
        require(RECEIPT["packages"] == PACKAGES, "Package pins changed")
        slots = [
            {"block": 0, "model": m, "task": d, "seed": 79001 + i * 2 + j}
            for i, m in enumerate(("qwen", "fisher"))
            for j, d in enumerate(("independent", "paired"))
        ]
        journal = Journal(WORK / "journal", slots)
        try:
            for model in ("qwen", "fisher"):
                guard()
                root = roots[model]
                with checkpoint_context(
                    model,
                    root / "checkpoint",
                    root / "staging-receipt.json",
                    WORK / model,
                    journal,
                    authorized=True,
                    settings_reader=effective_settings,
                ) as (tok, generate):
                    for slot in [s for s in slots if s["model"] == model]:
                        data = {
                            "dataset.csv": (DEV / (slot["task"] + ".csv")).read_bytes(),
                            "question.txt": (DEV / (slot["task"] + ".txt")).read_bytes(),
                        }
                        record = run_task(
                            slot,
                            data,
                            (SOURCE / "system-prompt.txt").read_text(),
                            tok,
                            generate,
                            RTool,
                            journal,
                            guard,
                        )
                        RECEIPT["trajectories"].append(record)
                        save()
                        require(
                            record["status"] == "FINAL_REPORT"
                            and any("tool" in t for t in record["turns"]),
                            "Smoke interface/execution failed",
                        )
        finally:
            journal.close()
        RECEIPT["status"] = "FOUR_TRAJECTORIES_RETURNED_OFFLINE_FORMAT_REVIEW_PENDING"
    except BaseException as error:
        RECEIPT["status"] = "NO_GO"
        RECEIPT["error"] = type(error).__name__ + ": " + str(error)
        RECEIPT["traceback"] = traceback.format_exc()
    finally:
        RECEIPT["finished_epoch"] = time.time()
        save()


if __name__ == "__main__":
    main()
