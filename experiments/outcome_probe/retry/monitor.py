"""Existing Fisher operator monitor adapted only to this one-shot budget/ref.

Use Kaggle status/quota/cancel-session APIs. No job submission, retries or training.
Session identity is copied from the authenticated notebook Edit link.
"""

import json
import threading
import time
from pathlib import Path

from kaggle.api.kaggle_api_extended import KaggleApi
from kagglesdk.kernels.types.kernels_api_service import ApiCancelKernelSessionRequest

ROOT = Path(__file__).resolve().parent / "receipts"
a = json.loads((ROOT / "attempt.json").read_text())
api = KaggleApi()
api.authenticate()
deadline = a["submitted_epoch"] + 3300
finished = threading.Event()


def cancel(reason):
    req = ApiCancelKernelSessionRequest()
    req.kernel_session_id = a["kernel_session_id"]
    event = {"epoch": time.time(), "reason": reason, "kernel_session_id": req.kernel_session_id}
    with api.build_kaggle_client() as client:
        client.kernels.kernels_api_client.cancel_kernel_session(req)
    event["request_returned_epoch"] = time.time()
    with (ROOT / "cancellation.jsonl").open("a") as stream:
        stream.write(json.dumps(event) + "\n")


def watchdog():
    if not finished.wait(max(0, deadline - time.time())):
        cancel("55-minute submission-based monitored shutdown; latency not guaranteed")


threading.Thread(target=watchdog, daemon=True).start()
try:
    while True:
        try:
            status = api.kernels_status(a["ref"])
            q = api.quota_view().gpu_quota
            event = {
                "epoch": time.time(),
                "status": status.status.name,
                "failure_message": status.failure_message,
                "quota_used_seconds": q.time_used.total_seconds(),
                "quota_reserved_seconds": q.time_reserved.total_seconds(),
                "paid_scaling_enabled": q.is_pay_to_scale_enabled,
            }
            with (ROOT / "monitor.jsonl").open("a") as stream:
                stream.write(json.dumps(event) + "\n")
            print(json.dumps(event), flush=True)
            if q.is_pay_to_scale_enabled:
                cancel("Paid scaling detected; stop")
                break
            if status.status.name not in ("QUEUED", "RUNNING"):
                if q.time_reserved.total_seconds() > 0:
                    cancel("Terminal workload; request release of remaining reservation")
                (ROOT / "terminal.json").write_text(json.dumps(event, indent=2) + "\n")
                break
        except Exception:
            cancel("Lost status/quota visibility; stop")
            raise
        if time.time() >= deadline:
            break
        finished.wait(min(30, max(0, deadline - time.time())))
finally:
    finished.set()
