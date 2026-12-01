"""Narrow persistent R transport inside a per-task Linux namespace/chroot.

This is not an R interpreter or scientific validator. Namespace privilege/support
and actual escape probes remain mandatory on Kaggle; no permissive fallback.
"""

import json
import os
import select
import signal
import subprocess
import tempfile
import time
import uuid
from pathlib import Path


def command(root, task):
    return [
        "unshare",
        "--mount",
        "--net",
        "--pid",
        "--fork",
        "--kill-child",
        "/bin/sh",
        str(Path(__file__).with_name("sandbox.sh")),
        str(root),
        str(task),
    ]


class RTool:
    def __init__(self, csv_bytes):
        self.directory = tempfile.TemporaryDirectory(prefix="fisher-p2-r-")
        base = Path(self.directory.name)
        base.chmod(0o700)
        task = base / "task"
        task.mkdir(mode=0o755)
        data = task / "dataset.csv"
        data.write_bytes(csv_bytes)
        data.chmod(0o444)
        root = base / "root"
        root.mkdir()
        self.buffer = b""
        self.proc = None
        try:
            self.proc = subprocess.Popen(
                command(root, task),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                start_new_session=True,
                close_fds=True,
                env={"PATH": "/usr/sbin:/usr/bin:/sbin:/bin"},
            )
            self._send('data <- read.csv("/task/dataset.csv")\n')
            result = self.execute('stopifnot(is.data.frame(data)); cat("R_READY")', timeout=30)
            if not result["success"] or "R_READY" not in result["stdout"]:
                raise RuntimeError("R isolation/bootstrap failed: " + result["stdout"])
        except BaseException:
            self.close()
            raise

    def _send(self, text):
        self.proc.stdin.write(text.encode())
        self.proc.stdin.flush()

    def execute(self, code, timeout=30):
        # A fresh unpredictable delimiter is transport framing, not evidence that
        # the model's R code is scientifically valid or unmodified.
        marker = ("\n__HOST_DONE_" + uuid.uuid4().hex + "__\n").encode()
        wrapped = (
            "tryCatch(eval(parse(text=" + json.dumps(code) + "), envir=.GlobalEnv), "
            'error=function(e) cat("R_ERROR:", conditionMessage(e), "\\n"))\n'
            "cat(" + json.dumps(marker.decode()) + ")\n"
        )
        start = time.monotonic()
        self._send(wrapped)
        try:
            while marker not in self.buffer:
                remaining = timeout - (time.monotonic() - start)
                if remaining <= 0:
                    output = self.buffer
                    self.buffer = b""
                    self.close()
                    return {
                        "success": False,
                        "timeout": True,
                        "stdout": output.decode(errors="replace"),
                    }
                ready, _, _ = select.select([self.proc.stdout], [], [], min(remaining, 0.1))
                if ready:
                    chunk = os.read(self.proc.stdout.fileno(), 65536)
                    if not chunk:
                        raise RuntimeError(
                            "R process terminated: " + self.buffer.decode(errors="replace")
                        )
                    self.buffer += chunk
            output, self.buffer = self.buffer.split(marker, 1)
            text = output.decode(errors="replace")
            return {"success": "R_ERROR:" not in text, "timeout": False, "stdout": text}
        except BaseException:
            self.close()
            raise

    def close(self):
        if self.proc is not None:
            if self.proc.poll() is None:
                os.killpg(self.proc.pid, signal.SIGKILL)
            self.proc.wait(timeout=5)
            self.proc.stdin.close()
            self.proc.stdout.close()
        self.directory.cleanup()
