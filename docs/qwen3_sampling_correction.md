# Qwen3 sampling correction — Issue #61

December 1, 2026 (America/Los_Angeles). **BLOCKED for requesting an execution-ready new one-shot authorization.** The minimal source correction passes CPU spy qualification. Actual pinned-library integration, future staging identity and current shared-resource admission remain unverified. No new execution is authorized here. Stop for investigator review.

## Reconciliation and historical evidence

The persistent RLVR worktree started clean at `3527c110ff859f822437a5c050f39e226d31cf8d`. That checkpoint and results commit `01f7df07933e1077a7ed699423a4316c7e37e9a1` share parent `aef06a6bbbc45d715f593f7147728eb8653fa6bc`. Results are already merged into main through PR #60 (`d121dd5`). Both commits were reconciled without conflict and preserved; the original checkpoint remains on `codex/rlvr-resume-audit`, with the reconciliation on `codex/rlvr-issue61-sampling`. The implementation branch `codex/rlvr-issue61-sampling-fix` starts from main so the PR adds only this correction and qualification. No local-only evidence was removed. No applicable AGENTS.md was found in the worktree or filesystem ancestors; `/Users/xq/.codex/AGENTS.md` was read and empty.

The actual local submitted wrapper and retained published copy are byte-identical. Their SHA-256, embedded payload SHA-256 and extracted runner SHA-256 match the historical [submission receipt](../experiments/qwen3_baseline_readiness/execution/receipts/submitted-source-sha256.json). The extracted runner matches `aef06a6` and supplies no temperature/top-p generation kwargs. The wrapper invokes that runner once in the restored runtime; returned package evidence records Transformers **4.56.2**. The pinned [upstream metadata](../experiments/qwen3_baseline_readiness/upstream_metadata.json) has temperature **0.7**, top-p **0.8**, top-k **20**, and config version **4.51.0**. The [runtime warning](../experiments/qwen3_baseline_readiness/execution/receipts/remote/runner.log) explicitly reports the temperature/top-p substitution.

Re-executing the historical metrics calculation in memory, suppressing its file write, reproduces [observed-metrics.json](../experiments/qwen3_baseline_readiness/execution/receipts/observed-metrics.json) exactly: **16/64 responses, 4/16 groups, D=16/16, E=0/16, F=7/16, zero mixed groups, zero truncations or interruptions**. The first impossible completed-group boundary is d04: maximum possible F=7+48=55/64. The other 48 slots remain unobserved. The raw receipt records zero optimizer updates; the submitted path contains no training. Historical terminal/release receipts report COMPLETE, zero GPU reservation and paid scaling disabled; this is retained provider evidence, not a new live quota check. Prior one-shot authorization is consumed. The [historical report](qwen3_baseline_screen_results.md) remains unchanged: these nonconforming samples are descriptive, **not a valid rejection under intended sampling, causal comparison or RL evidence**.

## Root cause and minimal correction

In the exact [Transformers 4.56.2 merge implementation](https://github.com/huggingface/transformers/blob/v4.56.2/src/transformers/generation/utils.py#L1570), generation kwargs have final priority. For model config versions at least 4.50, supplied config fields equal to global defaults first inherit model defaults. Both temperature=1 and top-p=1 equal global defaults; their config-only updates were therefore overwritten. Top-k=0 differs from global default 50, so it survives the fallback. This agrees with the retained warning; the override was not caused by the prompt or an investigator sampling choice.

The production diff adds only explicit `temperature=1.0` and `top_p=1.0` kwargs plus an explanatory comment at the existing `model.generate` call. The existing config construction, native EOS/pad guard and other call arguments stay intact. The resolved settings checked by the spy are:

| Setting | Value |
|---|---|
| do_sample / temperature / top_p / top_k | True / 1.0 / 1.0 / 0 |
| max_new_tokens / min_p / repetition_penalty / use_cache | 192 / None / 1.0 / True |
| BOS / EOS / pad | 151643 / [151645,151643] / 151643 |

Checkpoint/revision, tokenizer/native template, FP16/SDPA/runtime, prompts, verifier v1.0.0, references, seed 57001, order, grouping and all stopping/resource rules remain unchanged.

## CPU regression and provenance

[test_qwen3_sampling.py](../tests/test_qwen3_sampling.py) executes the **actual runner AST nodes** for local config loading, native EOS/pad validation, config update and the sole generation call. A lightweight config/model spy supplies retained native metadata, implements the relevant fallback followed by explicit-kwargs precedence, and captures the effective settings. Encoded inputs and stopping criteria must reach the boundary unchanged. No model, tensor, tokenizer or inference is constructed. This avoids a copied test config passing while the runner call regresses.

Removing the two new overrides reproduces effective 0.7/0.8 and fails the frozen-boundary assertion. The same assertion was also applied to the actual extracted historical submitted runner: it fails at 0.7/0.8. The corrected path passes. **This is a source/argument-precedence regression using a spy, not execution of the Transformers implementation or a hosted runtime check.** The existing read-only CPU environment lacks Transformers and Torch; no downloads or installations were performed to expand scope.

[sampling-correction.json](../experiments/qwen3_baseline_readiness/sampling-correction.json) binds the tested runner and test file hashes. A local source-only ZIP at `/private/tmp/issue61-candidate-source.zip` replaces only the runner member of the verified historical payload; the extracted candidate runner matches tested disk bytes, and every other member matches the prior payload. Its hash is recorded. No runnable submission wrapper or new admission was prepared, and nothing was submitted. Any future packaging must recheck these candidate source hashes and record the new wrapper/payload identity; historical submission hashes must never be reused as corrected-source proof.

Validation: **178 focused CPU tests passed**, covering sampling, existing Qwen3 boundaries, verifier, probe and retrospective. Ruff lint passes for the runner and both Qwen3 test files; Ruff format checks pass for changed Python files; `git diff --check` passes. The scientific manifest and historical results-evidence manifest match all retained bytes. Both checkpoint commits remain accessible and unchanged. No Fisher-R1, frontend or shared-status files were edited.

```sh
PYTHONDONTWRITEBYTECODE=1 /private/tmp/fisher-cpu-venv/bin/python -B -m pytest -p no:cacheprovider tests/test_qwen3_sampling.py tests/test_qwen3_baseline.py tests/test_statistical_verifier.py tests/test_outcome_probe.py tests/test_outcome_retrospective.py -q
/private/tmp/fisher-cpu-venv/bin/python -B -m ruff check --no-cache experiments/qwen3_baseline_readiness/run.py tests/test_qwen3_sampling.py tests/test_qwen3_baseline.py
```

## Remaining investigator boundary

Before execution-ready authorization, qualify the actual 4.56.2 configuration merge without weights in an existing approved environment, bind any newly staged/submitted bytes to this tested source, and separately establish current shared free quota and availability. Neither historical release nor short nonconforming timing establishes current admission or full-workload behavior. This issue authorizes none of the hosted work needed to close missing dependencies. No inference (including CPU), training, GPU allocation, Kaggle submission, download, install or paid compute occurred here.

If separately approved, one corrected attempt must start afresh: the same 16 permanently development-only prompts × four fresh completions, never combined with historical responses. Keep gates **F≥58/64, truncations≤3/64, D=13–57/64, E=7–57/64, ≥4 mixed groups/16**, mathematical-impossibility and operational stops, free-only monitored two device-GPU-hour target counting all cards, native timeout, early cancellation and terminal release audit. No tools, repair, fence removal, resampling, prompt/model sweep or automatic retry. A valid failure concludes this configuration; a pass only merits considering a separate training-feasibility proposal. This PR stops for investigator review without merge or execution.
