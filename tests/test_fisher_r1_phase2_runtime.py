"""Development-only inputs and mocked generation; never load model/tokenizer/R."""

import json
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest

from experiments.fisher_r1_phase2_runtime import backend
from experiments.fisher_r1_phase2_runtime import runtime as rt
from experiments.fisher_r1_phase2_runtime.backend import checkpoint_context
from experiments.fisher_r1_phase2_runtime.r_tool import command

DEV = Path(rt.__file__).with_name("dev")
SLOT = {"block": 0, "model": "qwen", "task": "development", "seed": 123}
SYSTEM = (rt.FROZEN / "system-prompt.txt").read_text()


class Tokenizer:
    def __init__(self, count=10):
        self.count = count
        self.messages = []

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs["tools"][0]["function"]["name"] == "run_r_code"
        assert kwargs == {
            "tools": kwargs["tools"],
            "enable_thinking": False,
            "add_generation_prompt": True,
            "tokenize": False,
        }
        self.messages.append([dict(m) for m in messages])
        return json.dumps(messages)

    def encode(self, prompt, **kwargs):
        assert kwargs == {"add_special_tokens": False}
        return [0] * self.count


class Tool:
    def __init__(self, error=False, timeout=False):
        self.closed = False
        self.calls = []
        self.error = error
        self.timeout = timeout

    def execute(self, code, timeout):
        assert 0 < timeout <= 30
        self.calls.append(code)
        return {
            "success": not self.error,
            "stdout": "R_ERROR: development" if self.error else "TOOL_ONLY",
            "timeout": self.timeout,
        }

    def close(self):
        self.closed = True


def inputs(design="independent"):
    return {
        "dataset.csv": (DEV / (design + ".csv")).read_bytes(),
        "question.txt": (DEV / (design + ".txt")).read_bytes(),
    }


def response(text="<answer>invalid development report", count=1, prompt_count=10):
    return {
        "text": text,
        "usage": {"completion_tokens": count, "prompt_tokens": prompt_count},
        "finish_reason": "stop",
    }


def execute(tmp_path, responses, *, tokenizer=None, tool=None, clock=None, guard=lambda: None):
    tokenizer = tokenizer or Tokenizer()
    tool = tool or Tool()
    journal = rt.Journal(tmp_path / "run", [SLOT])
    seen = []

    def generate(prompt, request, timeout):
        seen.append(request)
        assert 0 < timeout <= 720
        item = responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def factory(csv):
        assert csv == inputs()["dataset.csv"]
        return tool

    kwargs = {"clock": clock} if clock else {}
    try:
        record = rt.run_task(
            SLOT, inputs(), SYSTEM, tokenizer, generate, factory, journal, guard, **kwargs
        )
    finally:
        journal.close()
    events = [json.loads(line) for line in (tmp_path / "run/events.jsonl").read_text().splitlines()]
    return record, events, seen, tool, tokenizer


def test_native_interface_tool_trace_and_invalid_terminal(tmp_path):
    raw = '<think>development</think><code>cat("MODEL_CODE")'
    record, events, seen, tool, tokenizer = execute(tmp_path, [response(raw), response()])
    assert record["status"] == "FINAL_REPORT" and record["approved_axes"] is None
    assert tool.closed and tool.calls == ['cat("MODEL_CODE")']
    assert seen[0] == {**rt.SAMPLING, "model": "fisher-phase2", "max_tokens": 2048, "seed": 123}
    assert seen[1]["seed"] == 124
    assert record["turns"][0]["response"]["text"] == raw
    result = next(e["tool"] for e in events if e["event"] == "tool_result")
    assert result["stdout"] == "TOOL_ONLY" and result["origin"] == "trusted_host_record"
    assert result["csv_sha256"] == rt.sha(inputs()["dataset.csv"])
    assert tokenizer.messages[1][-1]["content"] == "<observation>\nTOOL_ONLY\n</observation>"
    assert "invalid development report</answer>" in record["terminal_turn"]
    assert [e["event"] for e in events] == [
        "plan",
        "started",
        "request",
        "response",
        "tool_request",
        "tool_result",
        "request",
        "response",
        "finished",
    ]


@pytest.mark.parametrize("counts", [[2048] * 4, [2000, 2000, 2000, 2000, 192]])
def test_exact_total_cap(tmp_path, counts):
    rec, _, seen, _, _ = execute(tmp_path, [response("continue", n) for n in counts])
    assert rec["status"] == "GENERATED_TOKEN_CAP" and rec["generated_tokens"] == 8192
    assert seen[-1]["max_tokens"] == counts[-1]


def test_turn_cap(tmp_path):
    rec, _, seen, tool, _ = execute(tmp_path, [response("continue")] * 10)
    assert rec["status"] == "TURN_CAP" and len(seen) == 10 and tool.closed


def test_context_cap_before_generation(tmp_path):
    rec, _, seen, _, _ = execute(tmp_path, [], tokenizer=Tokenizer(24576 - 2048 + 1))
    assert rec["status"] == "CONTEXT_EXHAUSTED" and not seen


def test_context_exact_boundary(tmp_path):
    rec, _, _, _, _ = execute(
        tmp_path, [response(prompt_count=24576 - 2048)], tokenizer=Tokenizer(24576 - 2048)
    )
    assert rec["status"] == "FINAL_REPORT"


@pytest.mark.parametrize("count,prompt_count", [(2049, 10), (-1, 10), (True, 10), (1, 11)])
def test_bad_backend_accounting_stops_with_raw_response(tmp_path, count, prompt_count):
    rec, events, _, tool, _ = execute(tmp_path, [response(count=count, prompt_count=prompt_count)])
    assert rec["availability"] == "infrastructure_missing" and tool.closed
    assert any(e["event"] == "response" for e in events)


def test_backend_failure_is_unknown_no_retry(tmp_path):
    rec, events, seen, tool, _ = execute(tmp_path, [ConnectionError("development disconnect")])
    assert rec["availability"] == "infrastructure_missing" and len(seen) == 1 and tool.closed
    assert events[-2]["event"] == "request" and events[-1]["event"] == "finished"


def test_recovered_r_error_is_preserved(tmp_path):
    rec, events, _, _, _ = execute(
        tmp_path, [response("<code>bad()"), response()], tool=Tool(error=True)
    )
    assert rec["status"] == "FINAL_REPORT"
    assert next(e for e in events if e["event"] == "tool_result")["tool"]["success"] is False


def test_r_timeout_stops_attempt(tmp_path):
    rec, _, seen, tool, _ = execute(tmp_path, [response("<code>repeat{}")], tool=Tool(timeout=True))
    assert rec["status"] == "R_TIMEOUT" and tool.closed and len(seen) == 1


@pytest.mark.parametrize(
    "text", ["<code>x</code><code>y</code>", "<code>x</code><answer>y</answer>"]
)
def test_conflicting_turn_not_executed(tmp_path, text):
    rec, _, _, tool, _ = execute(tmp_path, [response(text)])
    assert rec["status"] == "MALFORMED_TURN" and tool.calls == []


def test_elapsed_cap(tmp_path):
    ticks = iter([0, 721, 721])
    rec, _, seen, tool, _ = execute(tmp_path, [], clock=lambda: next(ticks))
    assert rec["status"] == "TRAJECTORY_TIMEOUT" and not seen and tool.closed


def test_hard_deadline_exception_keeps_partial_journal(tmp_path):
    rec, _, _, tool, _ = execute(tmp_path, [rt.TrajectoryTimeout("test")])
    assert rec["status"] == "TRAJECTORY_TIMEOUT" and tool.closed


def test_resource_stop_is_unknown(tmp_path):
    def guard():
        raise rt.ResourceStop("development cap")

    rec, events, seen, _, _ = execute(tmp_path, [], guard=guard)
    assert rec["availability"] == "infrastructure_missing" and not seen
    assert events[-1]["record"]["status"] == "RESOURCE_STOP"


def test_exclusive_run_no_retry_and_private_permissions(tmp_path):
    journal = rt.Journal(tmp_path / "run", [SLOT])
    try:
        journal.claim(SLOT)
        with pytest.raises(ValueError, match="No retry"):
            journal.claim(SLOT)
        with pytest.raises(FileExistsError):
            rt.Journal(tmp_path / "run", [SLOT])
        assert (tmp_path / "run").stat().st_mode & 0o777 == 0o700
        assert journal.path.stat().st_mode & 0o777 == 0o600
    finally:
        journal.close()


def test_task_allowlist_adversaries(tmp_path):
    task = tmp_path / "task"
    task.mkdir()
    for name, content in inputs().items():
        (task / name).write_bytes(content)
    assert rt.task_inputs(task) == inputs()
    (task / "references.json").write_text("SECRET")
    with pytest.raises(ValueError, match="allowlist"):
        rt.task_inputs(task)
    (task / "references.json").unlink()
    (task / "dataset.csv").unlink()
    (task / "dataset.csv").symlink_to(DEV / "paired.csv")
    with pytest.raises(ValueError, match="ordinary"):
        rt.task_inputs(task)
    alias = tmp_path / "alias"
    alias.symlink_to(task)
    with pytest.raises(ValueError, match="symlink"):
        rt.task_inputs(alias)


def test_namespace_boundary_specification():
    args = command(Path("/private-root"), Path("/one-task"))
    assert args[:6] == ["unshare", "--mount", "--net", "--pid", "--fork", "--kill-child"]
    source = Path(rt.__file__).with_name("sandbox.sh").read_text()
    assert 'mount --bind "$task" "$root/task"' in source
    assert "remount,bind,ro,nosuid,nodev,noexec" in source
    assert "--userspec=65534:65534" in source and "--no-new-privs" in source
    assert "/usr/bin/env -i" in source and "mount --bind /kaggle" not in source
    # Command/specification test only: NOT an actual Linux escape test on macOS.


def test_budget_includes_prior_setup_idle_and_reserve():
    assert rt.budget_guard(100, 200, 1000, 100) == 1200
    with pytest.raises(rt.ResourceStop):
        rt.budget_guard(100, 200, 86000, 0)
    with pytest.raises(ValueError):
        rt.budget_guard(100, 200, 0, 0, cap=86401)


def test_four_blocks_and_partial_stop_context_reset(tmp_path):
    # Host ordering metadata only; never expose real bank inputs to mocked model.
    plan = json.loads((rt.FROZEN / "bank/private/execution-plan.json").read_text())
    slots = rt.schedule(plan)
    assert len(slots) == 256
    assert [(s["block"], s["model"]) for s in slots[::32]] == [
        (b["block"], m) for b in plan["blocks"] for m in b["model_order"]
    ]
    journal = rt.Journal(tmp_path / "run", slots)
    calls, tokenizers, tools = [], [], []

    @contextmanager
    def model_context(model):
        calls.append(("load", model))
        tok = Tokenizer()
        tokenizers.append(tok)
        count = 0

        def generate(prompt, request, timeout):
            nonlocal count
            count += 1
            if count == 3:
                raise ConnectionError("STOP AFTER TWO")
            return response()

        try:
            yield tok, generate
        finally:
            calls.append(("unload", model))

    def tool_factory(csv):
        tool = Tool()
        tools.append(tool)
        return tool

    try:
        with pytest.raises(ValueError, match="authorization"):
            rt.run_blocks(
                slots,
                journal,
                lambda _: inputs(),
                SYSTEM,
                model_context,
                tool_factory,
                lambda: None,
            )
        result = rt.run_blocks(
            slots,
            journal,
            lambda _: inputs(),
            SYSTEM,
            model_context,
            tool_factory,
            lambda: None,
            authorized=True,
        )
    finally:
        journal.close()
    assert result["status"] == "STOPPED_PARTIAL" and len(journal.used) == 3
    assert calls == [("load", slots[0]["model"]), ("unload", slots[0]["model"])]
    assert all(t.closed for t in tools)
    assert all(len(m) == 2 and m[0]["content"] == SYSTEM for m in tokenizers[0].messages)
    assert all("TOOL_ONLY" not in m[1]["content"] for m in tokenizers[0].messages)


def test_exact_backend_arguments_and_cache_gates(tmp_path):
    args = rt.server_args("/checkpoint")
    for key, value in [
        ("--dtype", "half"),
        ("--kv-cache-dtype", "auto"),
        ("--pipeline-parallel-size", "2"),
        ("--tensor-parallel-size", "1"),
        ("--max-model-len", "24576"),
        ("--generation-config", "vllm"),
    ]:
        assert args[args.index(key) + 1] == value
    (tmp_path / "config.json").write_text("development config")
    model, revision = rt.MODELS["qwen"].split("@")
    receipt = {
        "model": model,
        "revision": revision,
        "status": "STAGED_CAST_FINITE",
        "conversion": {"nonfinite_fp16": 0},
        "files": {"checkpoint/config.json": {"sha256": rt.file_sha(tmp_path / "config.json")}},
    }
    rt.check_environment(rt.PACKAGES, "qwen", receipt, tmp_path)
    with pytest.raises(ValueError, match="packages"):
        rt.check_environment({}, "qwen", receipt, tmp_path)
    receipt["revision"] = "wrong"
    with pytest.raises(ValueError, match="pin"):
        rt.check_environment(rt.PACKAGES, "qwen", receipt, tmp_path)


def test_all_blocks_execute_sequentially_with_no_context_carryover(tmp_path):
    plan = json.loads((rt.FROZEN / "bank/private/execution-plan.json").read_text())
    slots = rt.schedule(plan)
    journal = rt.Journal(tmp_path / "run", slots)
    lifecycle = []

    @contextmanager
    def model_context(model):
        lifecycle.append(("load", model))
        tok = Tokenizer()

        def generate(prompt, request, timeout):
            assert len(json.loads(prompt)) == 2
            assert json.loads(prompt)[1]["content"].startswith(
                "## Research Question\nUnscored development"
            )
            return response()

        try:
            yield tok, generate
        finally:
            lifecycle.append(("unload", model))

    try:
        result = rt.run_blocks(
            slots,
            journal,
            lambda _: inputs(),
            SYSTEM,
            model_context,
            lambda _: Tool(),
            lambda: None,
            authorized=True,
        )
    finally:
        journal.close()
    assert result["status"] == "ALL_ATTEMPTED" and len(journal.used) == 256
    assert lifecycle == [
        (action, m)
        for b in plan["blocks"]
        for m in b["model_order"]
        for action in ("load", "unload")
    ]


def test_unload_failure_preserves_partial_and_stops(tmp_path):
    journal = rt.Journal(tmp_path / "run", [SLOT])

    @contextmanager
    def context(model):
        yield Tokenizer(), lambda *args, **kw: response()
        raise RuntimeError("GPU residency remains")

    try:
        result = rt.run_blocks(
            [SLOT],
            journal,
            lambda _: inputs(),
            SYSTEM,
            context,
            lambda _: Tool(),
            lambda: None,
            authorized=True,
        )
    finally:
        journal.close()
    assert result["status"] == "STOPPED_PARTIAL"
    events = [json.loads(s) for s in journal.path.read_text().splitlines()]
    assert events[-1]["event"] == "lifecycle_failure"
    assert any(e["event"] == "finished" for e in events)


def test_effective_settings_and_untrusted_stage_are_rejected(tmp_path):
    with pytest.raises(ValueError, match="Effective"):
        rt.check_effective_settings({"temperature": 0.3, "top_p": 0.9})
    p = tmp_path / "receipt.json"
    p.write_text("{}")
    with pytest.raises(ValueError, match="Untrusted"):
        rt.check_stage(rt.PACKAGES, "fisher", p, tmp_path)


def test_completion_api_plumbing_is_local_and_no_retry():
    called = []
    raw = {
        "choices": [{"text": "raw development", "finish_reason": "stop"}],
        "usage": {"completion_tokens": 1, "prompt_tokens": 10},
    }

    def create(**kwargs):
        called.append(kwargs)
        return SimpleNamespace(model_dump=lambda **_: raw)

    client = SimpleNamespace(
        max_retries=0,
        base_url="http://127.0.0.1:8000/v1/",
        completions=SimpleNamespace(create=create),
    )
    result = rt.completion_adapter(client)("development prompt", {"seed": 42}, timeout=5)
    assert result["raw_api_response"] == raw
    assert called == [{"prompt": "development prompt", "seed": 42, "timeout": 5}]
    client.max_retries = 1
    with pytest.raises(ValueError, match="retries"):
        rt.completion_adapter(client)


def test_host_input_lineage_rejects_mutation_and_path_escape(tmp_path):
    folder = tmp_path / "p2t0001"
    folder.mkdir()
    hashes = {}
    for name, data in inputs().items():
        (folder / name).write_bytes(data)
        hashes["p2t0001/" + name] = rt.sha(data)
    assert rt.verified_task(tmp_path, "p2t0001", hashes) == inputs()
    (folder / "dataset.csv").write_text("changed")
    with pytest.raises(ValueError, match="digest"):
        rt.verified_task(tmp_path, "p2t0001", hashes)
    with pytest.raises(ValueError, match="ID"):
        rt.verified_task(tmp_path, "../references.json", hashes)


def test_length_limited_fragment_does_not_gain_a_closing_wrapper(tmp_path):
    fragment = response("<answer>truncated development")
    fragment["finish_reason"] = "length"
    rec, _, _, _, _ = execute(tmp_path, [fragment])
    assert rec["terminal_turn"] == fragment["text"]
    assert "</answer>" not in rec["terminal_turn"]


def test_real_lifecycle_is_closed_before_imports_or_processes(tmp_path):
    with pytest.raises(ValueError, match="authorization"):
        with checkpoint_context("qwen", tmp_path, tmp_path / "receipt", tmp_path / "segment", None):
            pytest.fail("Must not reach a backend")
    assert not (tmp_path / "segment").exists()


@pytest.mark.parametrize("settings_ok", [True, False])
def test_backend_lifecycle_with_mocked_imports_processes_and_gpu(
    tmp_path, monkeypatch, settings_ok
):
    calls = []
    monkeypatch.setattr(backend.importlib.metadata, "version", lambda p: rt.PACKAGES[p])
    monkeypatch.setattr(backend, "check_stage", lambda *args: calls.append("stage_verified"))
    monkeypatch.setattr(backend, "gpu_rows", lambda: ["Tesla T4, 15360, 0"] * 2)
    monkeypatch.setattr(backend.os, "killpg", lambda *args: calls.append("server_stopped"))
    monkeypatch.setattr(backend.subprocess, "run", lambda *a, **kw: calls.append("ray_stopped"))
    monkeypatch.setattr(
        backend.subprocess,
        "Popen",
        lambda *a, **kw: SimpleNamespace(pid=42, poll=lambda: None, wait=lambda **kw: None),
    )
    monkeypatch.setattr(
        backend.threading,
        "Thread",
        lambda **kw: SimpleNamespace(
            start=lambda: None, join=lambda **kw: None, is_alive=lambda: False
        ),
    )

    @contextmanager
    def healthy(*args, **kwargs):
        yield SimpleNamespace(status=200)

    monkeypatch.setattr(
        backend.urllib.request, "build_opener", lambda *args: SimpleNamespace(open=healthy)
    )

    def effective(settings):
        calls.append("settings_inspected")
        if not settings_ok:
            raise ValueError("development settings mismatch")

    monkeypatch.setattr(backend, "check_effective_settings", effective)
    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoTokenizer=SimpleNamespace(from_pretrained=lambda *args, **kw: Tokenizer())
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "openai",
        SimpleNamespace(
            OpenAI=lambda **kw: SimpleNamespace(
                max_retries=0, base_url=kw["base_url"], close=lambda: calls.append("client_closed")
            )
        ),
    )
    journal = rt.Journal(tmp_path / "run", [SLOT])
    context = backend.checkpoint_context(
        "qwen",
        tmp_path,
        tmp_path / "receipt",
        tmp_path / "segment",
        journal,
        authorized=True,
        settings_reader=lambda *args: {"development": True},
    )
    try:
        if settings_ok:
            with context as (tok, generate):
                assert isinstance(tok, Tokenizer) and callable(generate)
                calls.append("yielded")
        else:
            with pytest.raises(ValueError, match="settings mismatch"):
                with context:
                    pytest.fail("Settings failure must precede generation")
    finally:
        journal.close()
    assert calls.index("stage_verified") < calls.index("settings_inspected")
    assert "server_stopped" in calls and "ray_stopped" in calls
    assert ("yielded" in calls) == settings_ok
