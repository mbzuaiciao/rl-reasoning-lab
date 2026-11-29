# EXP-020 · Approved Stage 1 runtime addendum

This addendum completes the [original frozen protocol](exp20_reward_protocol.md)
after the user explicitly approved only the missing SmolLM3-3B first shard and
one bounded Stage 1 execution. The original blocked JSON, fixture, protocol,
runner, freeze and artifact manifest remain intact. No prompt, scoring criterion,
graph, seed, difficulty band or feasibility threshold changes.

## Checkpoint preflight

The disk check found 93,497,753,600 bytes free before the 4,966,315,264-byte
first-shard download. The download completed once in 168.28 seconds, with
88,468,291,584 bytes free afterward. SHA-256:
`e5eed4113a925264c33e3cdf76cd9f547c06a207ef2270914a7274a2bf685ffd`.
Only `model-00001-of-00002.safetensors` was downloaded. Revision/blob metadata
was read from the public Hugging Face API; no other model, tokenizer, license
file, model card, generation config or dependency was downloaded. Existing cached
files are linked into `/private/tmp/exp20-smollm3-a07cc9a` to avoid copying shards.
The directory is local temporary storage and is not committed to Git.

Both shards match upstream LFS sizes and SHA-256 digests. All six cached
configuration/tokenizer/template/index files match their pinned Git blob IDs,
and local SHA-256 digests are recorded in `model_manifest.json`. The complete
tensor index was checked against both safetensors headers. License is Apache-2.0
as declared in upstream revision metadata and the previously inspected pinned
model card. No new license/model-card download was made.

The existing runtime loaded all 3,075,098,624 parameters as
`SmolLM3ForCausalLM`, CPU FP32, without missing, unexpected or mismatched keys.
All parameters have gradients disabled. Preparation performed zero forward or
generation calls. The preflight receipt records 23.93 seconds for verification,
loading and prompt preparation and 6,225,330,176 bytes peak process RSS; this
load-only observation is not a prediction of inference or GPU memory use.
The prior documentation-based Transformers/PEFT/TRL route remains plausible;
no adapter, optimizer, backward pass or Kaggle/GPU job was created.

## Full runtime and prompt freeze

`experiments/exp20/model_manifest.json` pins Python/platform and exact Torch,
Transformers, NumPy, safetensors, tokenizers and huggingface-hub versions. Use
existing dependencies via uv with `--offline --no-sync`. Inference stays local,
CPU FP32, four intra-operation threads, one inter-operation thread, SDPA
attention, deterministic Torch algorithms, model evaluation mode, and
`torch.inference_mode()`. Set HF/Transformers offline flags, no remote code,
no adapters, no training, no GPU offload, no network during execution.

Apply the exact checkpoint chat template to the original stored messages with
`enable_thinking=False` and `add_generation_prompt=True`. The template includes
an empty `<think>` prefill and a date-dependent system header. Override only its
`strftime_now` callable with the fixed date **28 November 2026** so that the
exact same template renders reproducibly; its source bytes and all user messages
remain unchanged. Record all rendered prompts, input token IDs, counts and
SHA-256 digests in `rendered_prompts.json` before any generation. Longest prompt
is 233 tokens; the context guard is 4,096 tokens without truncation.

Use a fresh `GenerationConfig`, not model-inherited generation defaults. Freeze
its full effective dictionary as well as the explicit settings: stochastic
sampling, temperature 0.8, top-p 0.95, top-k 0, repetition penalty 1, one beam,
maximum 256 generated tokens including EOS, EOS 128012, PAD 128004, BOS 128000,
KV caching within each call only. Decode generated tokens with special tokens
removed and tokenization-space cleanup disabled. Do not postprocess model text
before the unchanged strict scorer. Reset the CPU Torch RNG to each stored seed.
There is no cross-call cache, conversation, feedback or grammar-constrained
sampling. At most eight calls per graph and 192 calls total.

## One attempt and stopping behavior

Commit this addendum, runner, tests, verified model manifest, load receipt,
download receipt and rendered prompts with `stage1_freeze.json` **before**
sampling. The runner verifies all frozen files against disk and HEAD, the
checkpoint hashes and runtime versions before creating the attempt lock.
It never downloads. Its exclusive `sampling_attempt.json` lock prevents another
run, even with a different output filename. Do not resume or retry an incomplete
run. Partial results are a valid terminal endpoint.

Start the single **1,800-second wall timer before importing/loading the model**
in the execution process; it covers runtime setup, model load, tokenization and
all sampling. File hash verification and the separate successful load-only
preflight happen before that timer. A timeout/error stops the experiment;
retain completed rows and the active slot identity. Every completed response is
flushed/fsynced to an exclusive JSONL journal before advancing. Preserve the
journal and the final JSON, including raw text/token IDs, parsed paths/edges,
reward, diagnostics, stop reason, token counts, elapsed time and freeze commit.

All 24 groups must finish to evaluate GO/NO-GO; otherwise **INCONCLUSIVE**.
For a complete run, GO requires at least 8/24 mixed groups, at least 4/8 in one
band and at least 144/192 parseable completions. No criteria change, sample
exclusion, tuning or additional run follows any result. Descriptive diagnostics
and arithmetic replay use saved data only and never change training rewards.

## Execute once, then replay only

The approved execution command, after the freeze commit, is:

```bash
UV_CACHE_DIR=/tmp/exp20-uv-cache uv run --offline --no-sync python \
  experiments/exp20_stage1.py run \
  --snapshot /private/tmp/exp20-smollm3-a07cc9a \
  --output experiments/results/exp20_stage1.json
```

This command must not be rerun after its attempt lock exists. Replay requires
only the exact cached tokenizer, frozen files and saved outputs, not model loads:

```bash
UV_CACHE_DIR=/tmp/exp20-uv-cache uv run --offline --no-sync python \
  experiments/exp20_stage1.py replay --output experiments/results/exp20_stage1.json
```

Stop at the final decision. GO permits only a recommendation for a separately
approved Stage 2; no Stage 2 implementation, SFT, GRPO or other weight update is
authorized. No extra downloads, paid APIs, cloud jobs or further experiments.
