"""Phase I lifecycle adapted for an explicitly authorized future checkpoint segment.

Nothing executes on import; CPU tests exercise only the closed authorization gate.
No Kaggle submission/reservation, package installation or weight download.
"""

import importlib.metadata
import os
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from contextlib import contextmanager

from .runtime import (
    PACKAGES,
    check_effective_settings,
    check_stage,
    completion_adapter,
    require,
    server_args,
)


def gpu_rows():
    return (
        subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        .stdout.strip()
        .splitlines()
    )


@contextmanager
def checkpoint_context(
    model, checkpoint, receipt_path, segment_dir, journal, *, authorized=False, settings_reader=None
):
    """Yield native tokenizer/local completion callable; clean up before returning.

    Call only after fresh provider admission and native isolation probes. A caller
    must also capture provider/Docker/config/effective-settings evidence. Those
    checks cannot be proved by this process's requested command-line arguments.
    """
    require(authorized is True, "Separate model-loading authorization required")
    require(callable(settings_reader), "Host effective-settings inspection required")
    packages = {p: importlib.metadata.version(p) for p in PACKAGES}
    check_stage(packages, model, receipt_path, checkpoint)
    rows = gpu_rows()
    require(
        len(rows) == 2 and all("T4" in r and float(r.split(",")[1]) >= 15000 for r in rows),
        "Exactly two T4s required",
    )
    segment_dir.mkdir(mode=0o700)  # Never overwrite a previous/partial segment.
    log = (segment_dir / "server.log").open("x")
    (segment_dir / "server.log").chmod(0o600)
    stop = threading.Event()
    monitor_errors = []

    def monitor():
        try:
            path = segment_dir / "gpu-memory.csv"
            with path.open("x") as stream:
                path.chmod(0o600)
                while not stop.is_set():
                    for row in gpu_rows():
                        stream.write(str(time.time()) + "," + row + "\n")
                    stream.flush()
                    stop.wait(5)
        except Exception as error:
            monitor_errors.append(type(error).__name__ + ": " + str(error))

    server = None
    client = None
    watcher = threading.Thread(target=monitor, daemon=True)
    watcher.start()
    try:
        # Lazy imports only after the explicit gate; no trust_remote_code.
        from openai import OpenAI
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(
            checkpoint, local_files_only=True, trust_remote_code=False
        )
        args = [
            sys.executable,
            "-m",
            "vllm.entrypoints.openai.api_server",
            *server_args(checkpoint),
        ]
        journal.write(
            {
                "event": "backend_requested",
                "model": model,
                "packages": packages,
                "server_args": args,
                "hardware": rows,
            }
        )
        server = subprocess.Popen(
            args,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env={
                **os.environ,
                "HF_HUB_OFFLINE": "1",
                "TRANSFORMERS_OFFLINE": "1",
                "VLLM_NO_USAGE_STATS": "1",
                "DO_NOT_TRACK": "1",
                "RAY_DEDUP_LOGS": "0",
            },
        )
        start = time.monotonic()
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        while True:
            require(server.poll() is None and not monitor_errors, "Backend/monitor failed")
            require(time.monotonic() - start <= 600, "Checkpoint load exceeded 600 seconds")
            try:
                with opener.open("http://127.0.0.1:8000/health", timeout=2) as response:
                    if response.status == 200:
                        break
            except OSError:
                time.sleep(1)
        journal.write(
            {
                "event": "backend_ready",
                "model": model,
                "load_seconds": time.monotonic() - start,
                "hardware": gpu_rows(),
            }
        )
        effective = settings_reader(segment_dir / "server.log", checkpoint)
        check_effective_settings(effective)
        journal.write({"event": "effective_settings", "model": model, "settings": effective})
        client = OpenAI(
            base_url="http://127.0.0.1:8000/v1", api_key="unused", max_retries=0, timeout=720
        )
        generate = completion_adapter(client)

        def checked_generate(*args, **kwargs):
            require(server.poll() is None and not monitor_errors, "Backend/monitor failed")
            return generate(*args, **kwargs)

        yield tokenizer, checked_generate
    finally:
        cleanup_errors = []
        try:
            if server is not None:
                try:
                    os.killpg(server.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    server.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    os.killpg(server.pid, signal.SIGKILL)
                    server.wait(timeout=10)
        except Exception as error:
            cleanup_errors.append("server: " + str(error))
        # Phase I Ray worker teardown and independent post-unload residency gate.
        try:
            subprocess.run(["ray", "stop", "--force"], capture_output=True, check=True, timeout=60)
        except Exception as error:
            cleanup_errors.append("ray: " + str(error))
        finally:
            stop.set()
            watcher.join(timeout=12)
            try:
                if client is not None:
                    client.close()
            finally:
                log.close()
        remaining = gpu_rows()
        journal.write(
            {
                "event": "backend_released",
                "model": model,
                "hardware": remaining,
                "monitor_errors": monitor_errors,
                "cleanup_errors": cleanup_errors,
            }
        )
        require(not cleanup_errors, "Backend cleanup failed: " + str(cleanup_errors))
        require(not monitor_errors and not watcher.is_alive(), "Memory monitoring failed")
        require(all(float(r.split(",")[2]) < 2048 for r in remaining), "GPU residency remains")
