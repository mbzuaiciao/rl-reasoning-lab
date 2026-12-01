# Fisher-R1 Phase II v1.0.0 CPU bank, criteria and protocol

[Protocol](../../docs/fisher_r1_phase2_protocol_v1.md), machine-readable
`protocol.json`, fixed `system-prompt.txt`, one-shot generator, independent
R/Python references and pure evaluation/analysis helpers. Issue #76 explicitly
authorizes investigator review supported by AI/numerical checks in place of
independent human expert review. Neither independent expert approval nor
response-level review is claimed. Runtime execution remains unauthorized.

All scientific sources, seeds, serialization, prompts and criteria are committed
before the one bank draw. Generation refuses any existing bank, including a
failed/incomplete one. Qualification refuses another recorded attempt. A failed
reference/balance check means NO-GO: preserve the bank and stop, without redraw,
selection or automatic redesign. `freeze.json` may be created only after PASS
qualification and all focused tests. Never edit frozen inputs or rerun writers
against them; use `verify` for subsequent integrity checks.

The `bank/public/` tree contains only 128 CSV/question pairs. Only those files
and `system-prompt.txt` are eligible for a later model-visible mount. All bank
indices, references, labels, seeds, source, tests and manifests must stay outside
that mount. This filesystem layout is not itself a sandbox; later isolation
qualification is still required. Synthetic answer keys are retained under
`bank/private/` for reproducibility, not as future model inputs.

The review shuffle's seed and model/task-to-opaque-ID mapping live in the ignored
owner-only `private-review/` directory, outside Git. Only pre-output hash
commitments, opaque IDs and audit slots are published. Preserve that local
directory for later blinded review: public artifacts cannot independently
reconstruct or verify the private mapping. No judgments or response packets
have been created. Seed commitment precedes generation and no model output
exists at this stage. Blinding can still be compromised by style/prior exposure.

Existing dependencies: CPython 3.13.12, NumPy 2.2.6, SciPy 1.16.3, pytest 8.4.2;
WebR 0.6.1/base R 4.6.0 and Node 26.14.0. Nothing is installed. R runs on CPU
WebAssembly, not native R. Scalar Python mean/variance and incomplete-beta tails
are distinct from base R `t.test`/`pt`. Underflow fixtures preserve finite log-p
using [DLMF's hypergeometric representation](https://dlmf.nist.gov/8.17#E7).

The authorized one-shot sequence, from the dedicated worktree:

```sh
UV_CACHE_DIR=/tmp/fisher-preservation-uv-cache uv run --offline --no-project --python /tmp/fisher-cpu-venv/bin/python python -m experiments.fisher_r1_phase2_v1.workflow generate
node experiments/fisher_r1_phase2_v1/run_r.mjs /tmp/fisher-r-reference/node_modules/webr/dist/webr.mjs
UV_CACHE_DIR=/tmp/fisher-preservation-uv-cache uv run --offline --no-project --python /tmp/fisher-cpu-venv/bin/python python -m experiments.fisher_r1_phase2_v1.workflow qualify
UV_CACHE_DIR=/tmp/fisher-preservation-uv-cache uv run --offline --no-project --python /tmp/fisher-cpu-venv/bin/python python -m pytest tests/test_fisher_r1_phase2_v1.py -q --junitxml=/tmp/fisher-phase2-v1-tests.xml
UV_CACHE_DIR=/tmp/fisher-preservation-uv-cache uv run --offline --no-project --python /tmp/fisher-cpu-venv/bin/python python -m experiments.fisher_r1_phase2_v1.workflow freeze --junit /tmp/fisher-phase2-v1-tests.xml
```

Stop immediately if any step fails; do not rerun the generation/qualification
sequence to seek a passing bank. After a freeze, only the read-only integrity
command is appropriate:

```sh
UV_CACHE_DIR=/tmp/fisher-preservation-uv-cache uv run --offline --no-project --python /tmp/fisher-cpu-venv/bin/python python -m experiments.fisher_r1_phase2_v1.workflow verify
```

The freeze pins source/test/protocol/prompt files, all bank artifacts and the
approved statistical method's source/result dependencies. It cannot hash itself;
its SHA-256 is recorded in the release report/PR. `evaluate` is a pure criteria
function requiring reviewed T/C/E/X, independently verified own-procedure keys
and trusted execution evidence; report-number agreement is not executed
provenance. `route_trace` proposes routing only and never supplies approval.
`analyze` expects later locked outcomes, retains all 128 pairs and withholds CIs
with unknowns; it is not a review/unblinding workflow or runtime runner.

No models, arbitrary response R code, inference APIs, resource controller,
Kaggle/Cloud action or training component is included.
