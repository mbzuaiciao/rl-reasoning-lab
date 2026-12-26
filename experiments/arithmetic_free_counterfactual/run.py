"""One offline CPU run, including startup within 900 seconds; preserve every returned output."""

import argparse
import hashlib
import json
import signal
import subprocess
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from experiments import exp14_model_selection as model

from .evaluate import plan, score
from .fixture import HERE

ROOT = HERE.parents[1]
FLAGS = [
    "--offline",
    "--threads",
    "4",
    "--threads-batch",
    "4",
    "--gpu-layers",
    "0",
    "--no-op-offload",
    "--device",
    "none",
    "--ctx-size",
    "1024",
    "--parallel",
    "1",
    "--no-ui",
    "--no-agent",
    "--reasoning",
    "off",
    "--no-cache-prompt",
    "--cache-ram",
    "0",
    "--no-cache-idle-slots",
]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def verify_freeze():
    frozen = json.loads((HERE / "freeze.json").read_text())
    for name, expected in frozen.items():
        assert digest((ROOT / name).read_bytes()) == expected, name
    return frozen


def run(args):
    # One clock, before any runtime admission/startup. Two seconds reserved for teardown.
    started = time.monotonic()
    deadline = started + 898
    args.output.mkdir()  # Refuse overwrite/retry into an existing run.
    receipt = dict(
        started_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        status="infrastructure_failure",
        budget_seconds=900,
        work_seconds=898,
        model=model.MODEL,
        revision=model.REVISION,
        sampling=dict(model.SAMPLING, n_predict=24),
        flags=FLAGS,
        rows_returned=0,
        inflight=None,
        rendered={},
        smoke="not required; health/template/tokenization admission only",
    )
    server = None

    def expired(*_):
        if server is not None and server.poll() is None:
            server.kill()
        raise TimeoutError("900-second total wall limit")

    previous = signal.signal(signal.SIGALRM, expired)
    signal.setitimer(signal.ITIMER_REAL, 900)

    def remaining():
        left = deadline - time.monotonic()
        if left <= 0:
            raise TimeoutError("Work cutoff; two-second teardown reserve")
        return left

    def request(socket, endpoint, payload=None):
        return model.request(socket, endpoint, payload, timeout=remaining())

    def persist():
        temporary = args.output / "receipt.tmp"
        temporary.write_text(json.dumps(receipt, indent=2) + "\n")
        temporary.replace(args.output / "receipt.json")

    try:
        receipt["freeze"] = verify_freeze()
        receipt["freeze_sha256"] = digest((HERE / "freeze.json").read_bytes())
        receipt["freeze_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
        for name, expected in receipt["freeze"].items():
            committed = subprocess.check_output(["git", "show", f"HEAD:{name}"], cwd=ROOT)
            assert digest(committed) == expected, f"Not committed before inference: {name}"
        assert (
            subprocess.check_output(
                ["git", "show", "HEAD:experiments/arithmetic_free_counterfactual/freeze.json"],
                cwd=ROOT,
            )
            == (HERE / "freeze.json").read_bytes()
        )
        with args.gguf.open("rb") as stream:
            receipt["gguf_sha256"] = hashlib.file_digest(stream, "sha256").hexdigest()
        assert receipt["gguf_sha256"] == model.SHA256
        receipt["gguf_path"] = str(args.gguf)
        receipt["server_path"] = str(args.server)
        receipt["server_sha256"] = digest(args.server.read_bytes())
        receipt["backend"] = subprocess.check_output(
            [args.server, "--version"],
            text=True,
            stderr=subprocess.STDOUT,
            timeout=min(10, remaining()),
        ).strip()
        assert "commit 2a66703)" in receipt["backend"]
        fixture = json.loads((HERE / "fixture.json").read_text())
        with (
            TemporaryDirectory(prefix="issue88-") as directory,
            (args.output / "server.log").open("x") as log,
            (args.output / "responses.jsonl").open("x") as outputs,
        ):
            socket = Path(directory) / "llama.sock"
            server = subprocess.Popen(
                [args.server, "--model", args.gguf, "--host", socket, *FLAGS],
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            receipt["server_pid"] = server.pid
            startup_cutoff = min(deadline, time.monotonic() + 60)
            while True:
                remaining()
                if server.poll() is not None or time.monotonic() >= startup_cutoff:
                    raise RuntimeError("Pinned local backend failed startup admission")
                if socket.exists() and request(socket, "health").get("status") == "ok":
                    break
                time.sleep(0.1)
            receipt["props"] = request(socket, "props")
            # Native checkpoint template for every prompt, before any sampled response.
            for f in fixture["families"]:
                for variant, prompt in f["prompts"].items():
                    rendered = request(
                        socket,
                        "apply-template",
                        {"messages": [{"role": "user", "content": prompt["text"]}]},
                    )["prompt"]
                    tokens = request(socket, "tokenize", dict(content=rendered, add_special=True))[
                        "tokens"
                    ]
                    assert len(tokens) + 24 <= 1024, "Context admission failed"
                    receipt["rendered"][f["id"] + "/" + variant] = dict(
                        prompt=rendered, token_ids=tokens, length=len(tokens)
                    )
            receipt["preflight_seconds"] = time.monotonic() - started
            persist()
            for f, variant, slot, seed in plan(fixture):
                prompt = f["prompts"][variant]
                rendered = receipt["rendered"][f["id"] + "/" + variant]["prompt"]
                receipt["inflight"] = dict(family=f["id"], variant=variant, slot=slot, seed=seed)
                persist()
                result = request(
                    socket,
                    "completion",
                    dict(model.SAMPLING, prompt=rendered, seed=seed, n_predict=24),
                )
                row = dict(
                    **receipt["inflight"],
                    prompt=prompt["text"],
                    prompt_sha256=digest(prompt["text"].encode()),
                    rendered_prompt=rendered,
                    rendered_sha256=digest(rendered.encode()),
                    result=result,
                    completion_sha256=digest(result["content"].encode()),
                    score=score(result["content"], prompt, f["candidates"]),
                    elapsed_seconds=time.monotonic() - started,
                )
                outputs.write(json.dumps(row) + "\n")
                outputs.flush()
                receipt["rows_returned"] += 1
                receipt["inflight"] = None
                persist()
                if result["truncated"] or result["stop_type"] not in {"eos", "limit"}:
                    raise RuntimeError("Unexpected context truncation/stop; output preserved")
                if receipt["rows_returned"] % 12 == 0:
                    print(f"Returned {receipt['rows_returned']}/96", flush=True)
            receipt["status"] = "complete"
    except (Exception, KeyboardInterrupt) as exc:
        receipt["error"] = f"{type(exc).__name__}: {exc}"
        receipt["status"] = (
            "timeout"
            if isinstance(exc, (TimeoutError, subprocess.TimeoutExpired))
            else "infrastructure_failure"
        )
    finally:
        if server is not None:
            if server.poll() is None:
                server.kill()
            server.wait(timeout=1)
            receipt["server_returncode"] = server.returncode
            receipt["server_released"] = server.poll() is not None
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)
        receipt["total_seconds"] = time.monotonic() - started
        # Allow replay of failures that happen before the first model response.
        (args.output / "responses.jsonl").touch(exist_ok=True)
        persist()
        print(
            json.dumps({k: receipt[k] for k in ("status", "rows_returned", "total_seconds")}),
            flush=True,
        )
    return 0 if receipt["status"] == "complete" else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--gguf", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    raise SystemExit(run(parser.parse_args()))
