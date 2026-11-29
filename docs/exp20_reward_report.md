# EXP-020 · Pretrained GRPO reward-signal feasibility

[Issue #27](https://github.com/mbzuaiciao/rl-reasoning-lab/issues/27) · [Candidate protocol](https://github.com/mbzuaiciao/rl-reasoning-lab/blob/main/docs/exp20_reward_protocol.md) · [Machine-readable preflight](https://github.com/mbzuaiciao/rl-reasoning-lab/blob/main/experiments/results/exp20_reward_feasibility.json)

**BLOCKED at model preflight.** No graph completions were sampled, no weights were
downloaded, and no training or Stage 2 work was performed. The explicit issue
stopping rule applies: obtaining suitable weights needs approval. This result
is neither a failed reward gate nor evidence against GRPO.

## Checkpoint inventory and recommendation

The local Hugging Face cache contains metadata and only the second weight shard
for `HuggingFaceTB/SmolLM3-3B` revision
`a07cc9a04f16550a088caea529712d1d335b0ac1`. The index requires
`model-00001-of-00002.safetensors`, which is absent. The base variant has neither
shard and is not an instruction checkpoint. The raw preflight records indexed
weight size, exact revisions, present/missing safetensors filenames and SHA-256
hashes of the candidate's cached tokenizer/configuration/template files.

| Local candidate | Observed availability | Decision |
| --- | --- | --- |
| SmolLM3-3B, instruction model | First of two shards missing | Recommend completing the pinned snapshot after approval |
| SmolLM3-3B-Base | Both shards missing | Base checkpoint; unsuitable for this instruction-model pilot |
| SmolLM2-135M-Instruct | Complete safetensors and tokenizer | Technically trainable, but below the preferred 1–4B scope and smaller than the already studied 0.5B model; no silent substitution |
| SmolLM2-135M, distilgpt2, tiny-gpt2 | Small/base causal models; tiny-gpt2 lacks safetensors | Not an instruction-model replacement |
| FLAN-T5 small/large | Cached encoder-decoder safetensors | Different model/trainer path; no substitution |
| FinBERT, DistilBERT | Classification/masked-LM architectures | Not causal instruction policies |
| Qwen3.5-4B and Gemma 4 E4B | Cached quantized GGUF | Inference artifacts alone do not establish Transformers/LoRA trainability |
| Qwen3-14B and Gemma 4 E4B MLX | Quantized Apple runtime copies | Not the proposed unquantized Transformers training path |
| Ollama Gemma 3 12B / cloud manifest | Runtime manifest, outside target size or local-weight requirement | Not a suitable replacement |

The inventory scans standard Hugging Face snapshots, LM Studio models and Ollama
manifests. Its present/missing fields refer to safetensors, not every legacy
binary format. It does not claim to discover every arbitrary directory on the
machine. The historical `/tmp/exp11-qwen` snapshot and SFT adapter were absent;
the Qwen2.5-0.5B checkpoint was not found in the standard cache. Repeating its old
experiment unchanged would not address this issue in any case.

Recommend approval to download the missing first SmolLM3 shard (about 5 GB) plus the pinned
license/model card into an approved local directory. Keep the exact revision,
verify upstream weight digests, and commit the remaining model/runtime pins
before implementing or running inference. No download or fallback was attempted.

## Runtime and training-path assessment

The existing uv environment reports Python 3.13.12, Torch 2.15.0, Transformers
4.57.6 and PEFT 0.18.1 on macOS arm64. TRL is absent and was not installed.
The candidate's cached config identifies `SmolLM3ForCausalLM` and BF16 storage.
A future local inference configuration would use CPU FP32 and the exact cached
tokenizer/template; loading the incomplete model was deliberately not attempted.

The [pinned model card](https://huggingface.co/HuggingFaceTB/SmolLM3-3B/blob/a07cc9a04f16550a088caea529712d1d335b0ac1/README.md)
identifies an Apache-2.0 causal instruction model with Transformers support.
The proposed Kaggle route uses Transformers, PEFT attention-projection LoRA and
TRL's [GRPO trainer with a custom reward and PEFT configuration](https://huggingface.co/docs/trl/grpo_trainer).
This is a documentation-based compatibility assessment. It is **not measured GPU
feasibility**: no Kaggle session or GPU smoke test ran. FP16 backbone storage is
roughly 6 GB decimal before other memory use; actual memory/runtime and compatible
training package versions require a separately approved investigation. The
candidate protocol records the remaining template, dtype and resource decisions.

## Committed data and gate

| Measure | Recorded value |
| --- | --- |
| Completed groups | 0/24 planned |
| Sampled completions | 0/192 maximum |
| Mixed-reward groups | Not measured |
| Overall success, parseability, malformed and truncation rates | Not measured |
| Per-group variance and advantages | Not measured |
| Model inference calls / training steps | 0 / 0 |

| Development shortest-path depth | Planned groups | Complete groups | Mixed groups |
| --- | --- | --- | --- |
| 2 | 8 | 0 | Not sampled |
| 4 | 8 | 0 | Not sampled |
| 6 | 8 | 0 | Not sampled |

The single prospective gate requires 24 complete groups, at least 8/24 mixed
outcomes, at least 4/8 mixed groups in one band and at least 144/192 parseable
responses. These thresholds have **not been evaluated**. An interrupted sampling
run would be INCONCLUSIVE; a complete run failing any threshold would be NO-GO.
The blocked artifact has empty raw rows and null unmeasured statistics; empty
observations must not be presented as 0% success or 0% mixed groups.

## Offline deliverables and limits

The minimal runner inventories local files and writes an exclusive-create blocked
preflight artifact. It has no inference mode. Supporting functions reuse
`GraphTraversalTask`, EXP-011's strict grammar and `TraceEvaluator`, implement
binary complete-path reward and groupwise population variance/advantages, and
validate the deterministic fixture. No training dependency was added. Tests
cover malformed/answer-only/illegal/disconnected paths, legal detours, valid
prefixes, constant and mixed groups, exact gate boundaries, incomplete runs,
sampling-order rejection and missing-shard detection. Synthetic test outcomes
are controls only and never appear as experimental results.

All 24 oracle paths pass, independent BFS confirms shortest depths 2/4/6, and
each backbone decision offers two outgoing edges. Fixture topology differs from
the historical disjoint chains, and full backbone identities are mechanically
reserved against EXP-011/012. These are development-only fixtures, never future
held-out evaluation. Their prompt/parser/fixture/source hashes are frozen in
`experiments/exp20/freeze.json`. That is a **partial protocol freeze**; model
weights/runtime/template options remain pending. No experiment has begun.

EXP-011/012 retain their Qwen2.5 reward-floor and adapter no-go conclusions.
EXP-018/019 retain their inference-feedback no-go conclusions. Phase 10's
simulated treatment profiles do not establish pretrained-model trainability.
This blocked pilot supports no generalization, reasoning-improvement or RL
success claim, and has no outcome uncertainty interval to estimate. Because the
goal label is in the prompt, final-answer correctness alone can reflect copying
that label; only a complete legal path can earn reward.

## Reproduce the offline checks

From the existing repository environment, with a fresh output filename:

```bash
UV_CACHE_DIR=/tmp/exp20-uv-cache uv run --offline --no-sync python \
  experiments/exp20_reward_feasibility.py --output /tmp/exp20-preflight.json
UV_CACHE_DIR=/tmp/exp20-uv-cache uv run --offline --no-sync python -m pytest -q
UV_CACHE_DIR=/tmp/exp20-uv-cache uv run --offline --no-sync ruff check .
cd frontend
npm test
npm run check
npm run build
```

The inventory reflects the current machine, so another host need not reproduce
its filenames or package versions. Freeze verification and fixture regeneration
are deterministic. The command never downloads, loads a model or trains.

Validation: **168 Python tests passed**, including six new controls; repository
Ruff lint and changed-Python formatting checks passed. All 11 frontend tests,
Astro type checks (zero diagnostics) and the 25-page production build passed.
The report was visually inspected at 1440 × 1000 and 390 × 844, including mobile
dark mode. The status card and difficulty table fit both viewports without
page overflow and use existing light/dark design tokens. No model or GPU
verification was performed because preflight stopped before inference.

The direct `uv run pytest` executable initially failed collection because the
repository root was absent from its import path; `uv run python -m pytest`
passed the full suite without source changes. The sandbox initially denied the
local preview port; an approved local-only server allowed visual inspection.
No verification remains skipped except model inference and GPU feasibility at
the prescribed stopping boundary.

No sampling may be resumed from this blocked artifact. Obtain explicit weight
approval and complete the pre-inference manifest first; Stage 2 and all training
remain separately gated.
