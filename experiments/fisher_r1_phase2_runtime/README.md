# Phase II CPU runtime preparation

See the [readiness report](../../docs/fisher_r1_phase2_runtime_readiness.md) for
scope, blockers and the unapproved smoke proposal. No launch command is provided.
The scientific protocol/bank remain v1.0.0; offline scorer is v1.0.1.

Reproduce from the dedicated worktree using existing CPU tools:

```sh
UV_CACHE_DIR=/tmp/fisher-preservation-uv-cache uv run --offline --no-project --python /tmp/fisher-cpu-venv/bin/python python -m experiments.fisher_r1_phase2_runtime.check
UV_CACHE_DIR=/tmp/fisher-preservation-uv-cache uv run --offline --no-project --python /tmp/fisher-cpu-venv/bin/python python -m pytest tests/test_fisher_r1_phase2_runtime.py tests/test_fisher_r1_phase2_v1_overflow.py -q --junitxml=/tmp/fisher-phase2-runtime-tests.xml
UV_CACHE_DIR=/tmp/fisher-preservation-uv-cache uv run --offline --no-project --python /tmp/fisher-cpu-venv/bin/python ruff check experiments/fisher_r1_phase2_runtime tests/test_fisher_r1_phase2_runtime.py
UV_CACHE_DIR=/tmp/fisher-preservation-uv-cache uv run --offline --no-project --python /tmp/fisher-cpu-venv/bin/python ruff format --check experiments/fisher_r1_phase2_runtime tests/test_fisher_r1_phase2_runtime.py
sh -n experiments/fisher_r1_phase2_runtime/sandbox.sh
```

`check` reads the existing freeze/order/private commitments, never runs bank
writers or statistical references and prints no private seed/mapping values.
The tests use handwritten development bytes and mocks; real R/GPU/isolation
compatibility is explicitly unqualified on this macOS host.

For a separately authorized integration, reuse Phase I's server/process-group,
Ray cleanup, sampled memory monitor, offline install and session-specific
cancellation mechanisms. `server_args`, `check_stage` and
`check_effective_settings` specify the exact gates; `completion_adapter`
wraps an explicitly supplied local OpenAI client with `max_retries=0`.
`run_blocks` takes a context manager yielding `(tokenizer, generate)` which
must unload and confirm memory release on exit, a verified per-task loader,
`RTool` and the time-only resource guard. `backend.checkpoint_context` implements the reused model lifecycle behind a
closed authorization gate; it is tested with mocked imports/processes only.
Its required `settings_reader` must inspect actual host engine/config evidence
at smoke; no default assumes that requested settings became effective. No
provider operation or real model lifecycle is invoked or live-qualified here.

Before staging, call `verify_frozen` and export only allowlisted public files
and the common prompt; protected host control metadata is separate from the
R/model mount and never contains scientific reference keys. Keep source,
keys and private review artifacts off Kaggle. Do not import the offline
scorer/reference libraries into the model/tool context. The R namespace
script executes only under later explicit authorization, with no fallback
if unavailable. Keep raw journals/server/probe/provider records private and
outside Git; only locked, authorized review artifacts may be published later.
