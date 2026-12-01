# Qwen3 pinned-library sampling qualification — Issue #64

December 1, 2026 (America/Los_Angeles). **Library qualification: GO; the PR #62 pinned-library blocker is closed. Execution readiness: BLOCKED.** No screen or new execution authorization is implied.

The clean persistent RLVR worktree was synchronized to main `0f1e237` (merged PR #62) on `codex/rlvr-issue64-library-qualification`. Prior research branches/checkpoints and local evidence remain intact. No applicable AGENTS.md was found in the worktree or its filesystem ancestors; `/Users/xq/.codex/AGENTS.md` was read and empty. The [sampling correction](qwen3_sampling_correction.md), unchanged runner/tests, native metadata and historical warning were reviewed. This additive report supersedes only that report's missing-library finding; its historical evidence remains unchanged.

## Actual library check

[qualify_sampling.py](../experiments/qwen3_baseline_readiness/qualify_sampling.py) executes the runner's actual configuration-construction AST and intercepts its generation-call AST with a model-free receiver. It loads **only a local JSON generation config** made from retained native Qwen3 metadata. The receiver supplies the native `generation_config` attribute and delegates directly to **`GenerationMixin._prepare_generation_config` from installed Transformers 4.56.2**. There is no copied merge implementation, model/tokenizer construction, tensor computation, weight access, library `generate()`, forward pass or inference. Unknown input sentinels must pass through unchanged. The runner and prior regression hashes are checked against PR #62 provenance.

| Effective field | Old config-only path | Corrected explicit kwargs |
|---|---|---|
| do_sample | True | True |
| temperature / top_p | 0.7 / 0.8 | 1.0 / 1.0 |
| top_k / max_new_tokens | 0 / 192 | 0 / 192 |
| min_p / repetition_penalty / use_cache | None / 1.0 / True | None / 1.0 / True |
| BOS / EOS / pad | 151643 / [151645,151643] / 151643 | same |

The negative control removes only the two explicit kwargs. Its AST was compared with historical runner `aef06a6` and matches exactly, ignoring comments. The library warning about model-default fallback is expected: kwargs are applied afterward, and the returned effective configuration is asserted. Both paths resolve exactly as expected; no protocol adjustment was needed.

[library-qualification.json](../experiments/qwen3_baseline_readiness/library-qualification.json) records full resolved values, explicit kwargs, all 25 installed package versions, interpreter/platform, and SHA-256 of the check, tested runner, native metadata and installed library source. The installed `generation/utils.py` hash is `df1d630d771f802e7f0f9dbc8ded9bbfb5197714a5faa8ee307079457bd6860e`, identical to the retained historical diagnosis.

## Environment and reproduction

No existing accessible installation of Transformers was found. Under Issue #64's explicit permission, a new isolated environment/cache was created under `/private/tmp` from official PyPI binary wheels, with Transformers **4.56.2** and Torch **2.8.0** (macOS arm64 CPU build, `torch.version.cuda=None`). No CUDA packages or shared-environment changes. `uv pip check` passes. This is a configuration integration check on Python **3.13.12/macOS**, not a reproduction of hosted Python 3.11/Linux/CUDA, tokenization, FP16 execution, GPU fit, speed or full-workload behavior. Transitive versions are recorded in the receipt; the frozen hosted runtime is unchanged.

```sh
uv venv --python /private/tmp/fisher-cpu-venv/bin/python --no-python-downloads --cache-dir /private/tmp/rlvr-issue64-uv-cache /private/tmp/rlvr-issue64-venv
uv pip install --python /private/tmp/rlvr-issue64-venv/bin/python --cache-dir /private/tmp/rlvr-issue64-uv-cache --index-url https://pypi.org/simple --only-binary :all: 'transformers==4.56.2' 'torch==2.8.0'
uv pip check --python /private/tmp/rlvr-issue64-venv/bin/python --cache-dir /private/tmp/rlvr-issue64-uv-cache
PYTHONDONTWRITEBYTECODE=1 /private/tmp/rlvr-issue64-venv/bin/python -B -m experiments.qwen3_baseline_readiness.qualify_sampling
```

The last command sets Hugging Face/Transformers offline flags before library imports, emits the JSON receipt and checks all assertions. Existing focused tests were reused in the read-only CPU test environment: **178 passed** across Qwen3 sampling/boundaries, statistical verifier, outcome probe and retrospective. Relevant Ruff lint, new-file format and `git diff --check` pass. Scientific and historical evidence manifests match all retained bytes; checkpoints `3527c11`, `01f7df0` and `53ac195` remain accessible. No existing tracked files were modified.

## Investigator boundary

Only the pinned-library blocker is closed. Future staged/submitted source must still be bound to the unchanged PR #62 candidate runner hash (`fea1d359f709b089258ee1602b9b1dad6a1163c86dc508e8b7fd351192720f5e`), and current shared free GPU quota/availability must be separately verified. No live quota or hosted readiness is claimed. The prior one-shot authorization remains consumed; historical nonconforming responses remain descriptive, never a valid intended-protocol rejection or RL effect.

Any later corrected screen requires separate investigator authorization and must start afresh with all #57 prompts, seed/order/grouping, gates, stopping and free-only all-card resource/release rules. Do not fill historical slots. Frozen scientific fixtures, references, verifier, native template/EOS, checkpoint, hosted dtype/runtime and historical evidence remain unchanged. No GPU allocation, Kaggle submission, inference, training, paid compute, Fisher-R1 interference or shared frontend/status change occurred. Stop for investigator review without merging or executing a screen.
