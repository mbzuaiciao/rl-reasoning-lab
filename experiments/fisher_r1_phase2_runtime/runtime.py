"""Phase II adapter. Importing this module never loads a model or contacts a service.

Generation/tokenizer/tool factories are explicit dependencies, mocked in CPU tests.
No launch, provider submission, scientific scoring or automatic retry entry point.
"""

import hashlib
import json
import math
import os
import re
import signal
import time
from contextlib import contextmanager
from pathlib import Path

from .interface import _render_prompt, _restore_stop_tag, truncate_output

ROOT = Path(__file__).resolve().parents[2]
FROZEN = ROOT / "experiments/fisher_r1_phase2_v1"
FREEZE_SHA256 = "9c0edc2670adc3296385d4e35075b595b353356e0d6ddf3f60e80c19f9bb2139"
AMENDMENT_SHA256 = "1c935b4acd3e31cf080133bbfba7c5eab3674a78bfb498b82d5af87914279340"
MODELS = {
    "fisher": "May2222/Fisher-R1-7B@9da72c15ac1420737e6d1283d99a3b76138f7dc5",
    "qwen": "Qwen/Qwen2.5-Coder-7B-Instruct@c03e6d358207e414f1eca0bb1891e29f1db0e242",
}
PACKAGES = {
    "vllm": "0.26.0",
    "torch": "2.11.0+cu130",
    "transformers": "5.20.2",
    "ray": "2.60.0",
    "triton": "3.6.0",
    "openai": "2.54.0",
}
STAGING_RECEIPTS = {
    "fisher": "c6fd3229d363a2b0579761e7d892723a0bb9ab710121aebbe9107e7004587110",
    "qwen": "dae4b0c32165fcc5e85376807058258f97da7ad95612dc29dc467cfe74c67c08",
}
# Disable checkpoint generation defaults at server startup; specify every sampling
# override used by Phase I explicitly on every request. Inspect effective settings
# at the separately authorized smoke, including native EOS/tokenizer configuration.
SAMPLING = {
    "temperature": 0.3,
    "top_p": 0.9,
    "stop": ["</code>", "</answer>"],
    "extra_body": {"top_k": -1, "min_p": 0.0, "repetition_penalty": 1.0},
    "frequency_penalty": 0.0,
    "presence_penalty": 0.0,
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class TrajectoryTimeout(Exception):
    pass


@contextmanager
def wall_cap():
    """Main-thread POSIX hard trajectory deadline, including tool initialization."""

    def expired(*_):
        raise TrajectoryTimeout("720-second trajectory wall cap")

    require(signal.getitimer(signal.ITIMER_REAL) == (0.0, 0.0), "Another alarm is active")
    old = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, 720)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def verify_frozen():
    from experiments.fisher_r1_phase2_v1.amendments.v1_0_1.verify import verify

    require(sha((FROZEN / "freeze.json").read_bytes()) == FREEZE_SHA256, "Freeze pin")
    require(
        sha((FROZEN / "amendments/v1_0_1/amendment.json").read_bytes()) == AMENDMENT_SHA256,
        "Amendment pin",
    )
    return verify()


def schedule(plan):
    """Host-only ordering, never a model/tool input; keep all unattempted slots."""
    seeds = {(x["model"], x["task_id"]): x["sampling_seed"] for x in plan["sampling"]}
    require(len(seeds) == 256 and len(plan["sampling"]) == 256, "256 unique slots required")
    require(len(plan["blocks"]) == 4, "Four blocks required")
    rows = []
    seen = set()
    first = plan["blocks"][0]["model_order"]
    require(sorted(first) == ["fisher", "qwen"], "Model labels")
    for index, block in enumerate(plan["blocks"]):
        require(block["block"] == index and len(block["tasks"]) == 32, "Block shape")
        require(block["model_order"] == (first if index % 2 == 0 else first[::-1]), "Alternation")
        require(not seen.intersection(block["tasks"]), "Repeated task")
        seen.update(block["tasks"])
        for model in block["model_order"]:
            for task in block["tasks"]:
                seed = seeds[(model, task)]
                require(type(seed) is int and 0 <= seed < 2**32, "Sampling seed")
                rows.append({"block": index, "model": model, "task": task, "seed": seed})
    require(len(seen) == 128 and len({r["seed"] for r in rows}) == 256, "Task/seed count")
    require({(r["model"], r["task"]) for r in rows} == set(seeds), "Sampling coverage")
    return rows


def server_args(checkpoint):
    """Same Phase I backend; no process is created here."""
    return [
        "--model",
        str(checkpoint),
        "--served-model-name",
        "fisher-phase2",
        "--dtype",
        "half",
        "--kv-cache-dtype",
        "auto",
        "--pipeline-parallel-size",
        "2",
        "--tensor-parallel-size",
        "1",
        "--distributed-executor-backend",
        "ray",
        "--max-model-len",
        "24576",
        "--max-num-seqs",
        "1",
        "--max-num-batched-tokens",
        "1024",
        "--enable-chunked-prefill",
        "--enforce-eager",
        "--attention-backend",
        "TRITON_ATTN",
        "--gpu-memory-utilization",
        "0.85",
        "--generation-config",
        "vllm",
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
    ]


def check_environment(packages, model, receipt, checkpoint):
    """Read bytes only. Call before any future model load; no current cache claim."""
    require(packages == PACKAGES, "Backend packages changed")
    require(receipt["model"] + "@" + receipt["revision"] == MODELS[model], "Model pin")
    require(receipt["status"] == "STAGED_CAST_FINITE", "Staging status")
    require(receipt["conversion"]["nonfinite_fp16"] == 0, "Nonfinite checkpoint")
    for name, meta in receipt["files"].items():
        if not name.startswith("checkpoint/"):
            continue
        path = checkpoint / name.removeprefix("checkpoint/")
        require(
            not path.is_symlink() and path.resolve().is_relative_to(checkpoint.resolve()),
            "Cache path",
        )
        require(file_sha(path) == meta["sha256"], "Cache digest: " + name)


def check_stage(packages, model, receipt_path, checkpoint):
    require(file_sha(receipt_path) == STAGING_RECEIPTS[model], "Untrusted staging receipt")
    check_environment(packages, model, json.loads(receipt_path.read_text()), checkpoint)


def check_effective_settings(actual):
    """Host-captured resolved engine/sampling settings, not a model assertion.

    CPU tests only check this validator. Both real engines must independently
    supply this evidence at smoke; a differing/missing setting blocks execution.
    """
    expected = {
        "temperature": 0.3,
        "top_p": 0.9,
        "top_k": -1,
        "min_p": 0.0,
        "repetition_penalty": 1.0,
        "frequency_penalty": 0.0,
        "presence_penalty": 0.0,
        "dtype": "float16",
        "kv_cache_dtype": "float16",
        "max_model_len": 24576,
        "pipeline_parallel_size": 2,
        "tensor_parallel_size": 1,
        "max_num_seqs": 1,
        "attention_backend": "TRITON_ATTN",
        "enforce_eager": True,
        "gpu_memory_utilization": 0.85,
        "max_num_batched_tokens": 1024,
        "enable_chunked_prefill": True,
        "generation_config": "vllm",
    }
    require(all(actual.get(k) == v for k, v in expected.items()), "Effective settings differ")
    return expected


def completion_adapter(client):
    """Reuse Phase I's local OpenAI completion interface, never create a client."""
    require(client.max_retries == 0, "SDK retries must be disabled")
    require(str(client.base_url).rstrip("/") == "http://127.0.0.1:8000/v1", "Local backend only")

    def generate(prompt, request, timeout):
        response = client.completions.create(prompt=prompt, timeout=timeout, **request)
        raw = response.model_dump(mode="json")
        choice = raw["choices"][0]
        return {
            "text": choice["text"] or "",
            "finish_reason": choice["finish_reason"],
            "usage": raw["usage"],
            "raw_api_response": raw,
        }

    return generate


def task_inputs(task_dir):
    """Read exactly two ordinary files; no recursive copy or metadata forwarding."""
    require(not task_dir.is_symlink(), "Task symlink")
    require(
        {p.name for p in task_dir.iterdir()} == {"question.txt", "dataset.csv"}, "Task allowlist"
    )
    values = {}
    for name in ("question.txt", "dataset.csv"):
        p = task_dir / name
        require(p.is_file() and not p.is_symlink(), "Input must be an ordinary file")
        values[name] = p.read_bytes()
    return values


def verified_task(public_root, task, expected_hashes):
    """Future host loader; hash map is exported from the verified input allowlist.

    Hash map contains only public file digests, never scientific/reference keys.
    Do not mount this map, plan, source or logs into the R namespace.
    """
    require(re.fullmatch(r"p2t\d{4}", task) is not None, "Task ID")
    folder = public_root / task
    require(folder.resolve().parent == public_root.resolve(), "Task path escape")
    values = task_inputs(folder)
    for name, data in values.items():
        require(sha(data) == expected_hashes[f"{task}/{name}"], "Task input digest")
    return values


class Journal:
    """Exclusive run directory and append/fsync records: never resume by retrying."""

    def __init__(self, directory, slots):
        directory.mkdir(mode=0o700)  # Existing/partial run is deliberately refused.
        self.path = directory / "events.jsonl"
        self.handle = self.path.open("x", encoding="utf-8")
        self.path.chmod(0o600)
        self.used = set()
        self.write(
            {
                "event": "plan",
                "slots": slots,
                "freeze": FREEZE_SHA256,
                "amendment": AMENDMENT_SHA256,
                "scorer": "1.0.1",
            }
        )

    def write(self, event):
        self.handle.write(json.dumps(event, allow_nan=False) + "\n")
        self.handle.flush()
        os.fsync(self.handle.fileno())

    def claim(self, slot):
        key = (slot["model"], slot["task"])
        require(key not in self.used, "No retry")
        self.used.add(key)
        self.write({"event": "started", "slot": slot, "epoch": time.time()})

    def close(self):
        self.handle.close()


class ResourceStop(Exception):
    pass


def budget_guard(submitted_epoch, now, prior_device_seconds, forecast_seconds, cap=86400):
    """Two allocated devices charged from submission, including idle/setup/teardown.

    Caller supplies a time-only forecast incl. remaining block loads (up to eight),
    never scores. Retain 120 elapsed seconds for teardown; cap can only be lowered.
    External owner still must cancel and confirm provider release.
    """
    require(0 < cap <= 86400 and 0 <= prior_device_seconds <= cap, "Resource ceiling")
    require(
        now >= submitted_epoch and math.isfinite(forecast_seconds) and forecast_seconds >= 0,
        "Forecast",
    )
    charged = prior_device_seconds + 2 * (now - submitted_epoch)
    if charged + 2 * (1.25 * forecast_seconds + 120) > cap:
        raise ResourceStop("Forecast plus shutdown reserve exceeds remaining device ceiling")
    return charged


def run_blocks(
    slots,
    journal,
    input_loader,
    system_prompt,
    model_context,
    tool_factory,
    resource_guard,
    *,
    authorized=False,
):
    """Sequential block driver with injected Phase I lifecycle, no provider API.

    model_context(model) must yield (native tokenizer, generate) and on exit stop
    the server/process group and Ray, then verify GPU residency <2048 MiB/device
    before returning. A failed exit aborts the entire run. Never auto-resume.
    """
    require(authorized is True, "Separate execution authorization required")
    from itertools import groupby

    for (_, model), group in groupby(slots, key=lambda s: (s["block"], s["model"])):
        try:
            resource_guard()
            journal.write({"event": "model_loading", "model": model, "epoch": time.time()})
            stop = None
            with model_context(model) as (tokenizer, generate):
                journal.write({"event": "model_loaded", "model": model, "epoch": time.time()})
                for slot in group:
                    resource_guard()
                    record = run_task(
                        slot,
                        input_loader(slot["task"]),
                        system_prompt,
                        tokenizer,
                        generate,
                        tool_factory,
                        journal,
                        resource_guard,
                    )
                    if record["availability"] == "infrastructure_missing":
                        stop = slot
                        break
            journal.write({"event": "model_unloaded", "model": model, "epoch": time.time()})
            if stop:
                return {"status": "STOPPED_PARTIAL", "last": stop}
        except Exception as error:
            journal.write(
                {
                    "event": "lifecycle_failure",
                    "model": model,
                    "error": type(error).__name__ + ": " + str(error),
                }
            )
            return {"status": "STOPPED_PARTIAL"}
    return {"status": "ALL_ATTEMPTED"}


def run_task(
    slot,
    inputs,
    system_prompt,
    tokenizer,
    generate,
    tool_factory,
    journal,
    resource_guard=lambda: None,
    clock=time.monotonic,
):
    with wall_cap():
        return _run_task(
            slot,
            inputs,
            system_prompt,
            tokenizer,
            generate,
            tool_factory,
            journal,
            resource_guard,
            clock,
        )


def _run_task(
    slot,
    inputs,
    system_prompt,
    tokenizer,
    generate,
    tool_factory,
    journal,
    resource_guard=lambda: None,
    clock=time.monotonic,
):
    """One attempt. generate(prompt, request, timeout) must have SDK retries=0.

    tool_factory accepts only this task's CSV bytes. It must enforce a fresh
    isolated persistent R process and cleanup; no keys/procedure labels provided.
    Returned records are provenance for review, never T/C/E approval.
    """
    journal.claim(slot)
    start = clock()
    record = {
        "slot": slot,
        "status": "STARTED",
        "availability": "observed",
        "turns": [],
        "generated_tokens": 0,
        "prefill_tokens": 0,
        "csv_sha256": sha(inputs["dataset.csv"]),
        "question_sha256": sha(inputs["question.txt"]),
        "system_sha256": sha(system_prompt.encode()),
        "approved_axes": None,
    }
    tool = None
    messages = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": "## Research Question\n"
            + inputs["question.txt"].decode().strip()
            + "\n\n## Dataset\nThe dataset has been pre-loaded as `data`.",
        },
    ]
    try:
        resource_guard()
        tool = tool_factory(inputs["dataset.csv"])
        for turn in range(10):
            resource_guard()
            remaining_time = 720 - (clock() - start)
            if remaining_time <= 0:
                record["status"] = "TRAJECTORY_TIMEOUT"
                break
            limit = min(2048, 8192 - record["generated_tokens"])
            if limit <= 0:
                record["status"] = "GENERATED_TOKEN_CAP"
                break
            prompt = _render_prompt(tokenizer, messages)
            tokens = len(tokenizer.encode(prompt, add_special_tokens=False))
            if tokens + limit > 24576:
                record["status"] = "CONTEXT_EXHAUSTED"
                break
            request = {
                **SAMPLING,
                "model": "fisher-phase2",
                "max_tokens": limit,
                "seed": slot["seed"] + turn,
            }
            step = {
                "turn": turn + 1,
                "prompt": prompt,
                "prompt_sha256": sha(prompt.encode()),
                "rendered_tokens": tokens,
                "request": request,
            }
            record["turns"].append(step)
            journal.write({"event": "request", "slot": slot, **step})
            before = clock()
            response = generate(prompt, request, timeout=remaining_time)
            # Preserve raw backend receipt before validating its counts/content.
            step["response"] = response
            step["api_wall_seconds"] = clock() - before
            journal.write({"event": "response", "slot": slot, **step})
            resource_guard()
            usage = response["usage"]
            require(
                type(usage["completion_tokens"]) is int
                and 0 <= usage["completion_tokens"] <= limit,
                "Backend token cap violation",
            )
            require(
                type(usage["prompt_tokens"]) is int and usage["prompt_tokens"] == tokens,
                "Template/token accounting mismatch",
            )
            record["generated_tokens"] += usage["completion_tokens"]
            record["prefill_tokens"] += usage["prompt_tokens"]
            if clock() - start >= 720:
                record["status"] = "TRAJECTORY_TIMEOUT"
                break
            raw = response["text"]
            # A token-limited fragment is not a stop-delimited complete wrapper.
            # Preserve it verbatim for the unchanged offline parser/reviewer.
            text = _restore_stop_tag(raw) if response["finish_reason"] == "stop" else raw
            step["content"] = text  # Raw response above retains omitted-stop bytes.
            code = re.findall(r"<code>(.*?)</code>", text, re.S)
            if code:
                if len(code) != 1 or "<answer>" in text:
                    record["status"] = "MALFORMED_TURN"
                    break
                source = code[0].strip()
                messages.append(
                    {"role": "assistant", "content": text.split("</code>")[0] + "</code>"}
                )
                journal.write(
                    {
                        "event": "tool_request",
                        "slot": slot,
                        "turn": turn + 1,
                        "code": source,
                        "csv_sha256": record["csv_sha256"],
                    }
                )
                before = clock()
                result = tool.execute(source, timeout=min(30, 720 - (clock() - start)))
                step["tool"] = {
                    "origin": "trusted_host_record",
                    "code": source,
                    "code_sha256": sha(source.encode()),
                    "csv_sha256": record["csv_sha256"],
                    "wall_seconds": clock() - before,
                    **result,
                }
                journal.write(
                    {"event": "tool_result", "slot": slot, "turn": turn + 1, "tool": step["tool"]}
                )
                resource_guard()
                if result.get("timeout"):
                    record["status"] = "R_TIMEOUT"
                    break
                messages.append(
                    {
                        "role": "user",
                        "content": "<observation>\n"
                        + truncate_output(result["stdout"])
                        + "\n</observation>",
                    }
                )
            elif "<answer>" in text:
                record["terminal_turn"] = text
                record["status"] = "FINAL_REPORT"  # Not a claim of valid reporting.
                break
            else:
                messages.extend(
                    [
                        {"role": "assistant", "content": text},
                        {
                            "role": "user",
                            "content": "Continue using the required code or final-answer structure.",
                        },
                    ]
                )
        else:
            record["status"] = "TURN_CAP"
    except TrajectoryTimeout as error:
        record.update(status="TRAJECTORY_TIMEOUT", error=str(error))
    except ResourceStop as error:
        record.update(
            status="RESOURCE_STOP", availability="infrastructure_missing", error=str(error)
        )
    except Exception as error:
        # Backend/transport/unknown failures must not become scientific failures.
        record.update(
            status="INFRASTRUCTURE_MISSING",
            availability="infrastructure_missing",
            error=type(error).__name__ + ": " + str(error),
        )
    except BaseException as error:
        record.update(
            status="INTERRUPTED", availability="infrastructure_missing", error=type(error).__name__
        )
        raise
    finally:
        if tool is not None:
            try:
                tool.close()
            except Exception as error:
                record.update(
                    status="CLEANUP_FAILED",
                    availability="infrastructure_missing",
                    cleanup_error=type(error).__name__ + ": " + str(error),
                )
        record["wall_seconds"] = clock() - start
        journal.write({"event": "finished", "record": record})
    return record
