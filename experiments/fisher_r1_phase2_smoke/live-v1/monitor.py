"""One-session operator monitor and separate-process deadline watchdog.

Same authenticated quota/status/session-cancel interfaces as Phase I. No submits.
Run `monitor.py watchdog` separately before submission, then `monitor.py`.
"""

import json
import sys
import time
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.kernels.types.kernels_api_service import ApiCancelKernelSessionRequest

ROOT = Path(__file__).parent / "private"
api = KaggleApi()
api.authenticate()


def write(name, value):
    p = ROOT / name
    temp = p.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(p)


def append(name, value):
    with (ROOT / name).open("a") as stream:
        stream.write(json.dumps(value) + "\n")


def cancel(reason):
    a = json.loads((ROOT / "attempt.json").read_text())
    if not a.get("kernel_session_id"):
        write(
            "attention.json",
            {
                "reason": "Session identity unavailable; operator cancellation required",
                "epoch": time.time(),
            },
        )
        return False
    req = ApiCancelKernelSessionRequest()
    req.kernel_session_id = a["kernel_session_id"]
    # Independent client from the polling connection, no unrelated workload touched.
    with api.build_kaggle_client() as client:
        client.kernels.kernels_api_client.cancel_kernel_session(req)
    append(
        "cancellation.jsonl",
        {"epoch": time.time(), "reason": reason, "kernel_session_id": req.kernel_session_id},
    )
    return True


def main():
    mode = "watchdog" if len(sys.argv) > 1 else "monitor"
    write(mode + "-ready.json", {"epoch": time.time(), "authenticated": True})
    while not (ROOT / "attempt.json").exists():
        if (ROOT / "abandon.json").exists():
            return
        time.sleep(1)
    a = json.loads((ROOT / "attempt.json").read_text())
    deadline = a["submitted_epoch"] + 5100
    if mode == "watchdog":
        while not (ROOT / "terminal.json").exists():
            if time.time() >= deadline or (ROOT / "attention.json").exists():
                try:
                    cancel("Independent deadline/visibility watchdog")
                except Exception as error:
                    append("watchdog-errors.jsonl", {"epoch": time.time(), "error": str(error)})
                time.sleep(10)
            else:
                time.sleep(min(10, max(0, deadline - time.time())))
        return
    while True:
        try:
            s = api.kernels_status(a["ref"])
            q = api.quota_view().gpu_quota
            event = {
                "epoch": time.time(),
                "status": s.status.name,
                "failure_message": s.failure_message,
                "quota_used_seconds": q.time_used.total_seconds(),
                "quota_reserved_seconds": q.time_reserved.total_seconds(),
                "paid_scaling_enabled": q.is_pay_to_scale_enabled,
            }
            append("monitor.jsonl", event)
            print(json.dumps(event), flush=True)
            if q.is_pay_to_scale_enabled or time.time() >= deadline:
                cancel("Paid scaling or submission-based deadline")
            if s.status.name not in ("QUEUED", "RUNNING") and q.time_reserved.total_seconds() == 0:
                write("terminal.json", event)
                return
        except Exception as error:
            write(
                "attention.json",
                {"epoch": time.time(), "reason": type(error).__name__ + ": " + str(error)},
            )
            try:
                cancel("Loss of status/quota visibility")
            except Exception as secondary:
                append("monitor-errors.jsonl", {"epoch": time.time(), "error": str(secondary)})
        time.sleep(30)


if __name__ == "__main__":
    main()
