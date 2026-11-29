# EXP-020B · Cache-corrected runtime feasibility

[Issue #29](https://github.com/mbzuaiciao/rl-reasoning-lab/issues/29) · [Frozen protocol](https://github.com/mbzuaiciao/rl-reasoning-lab/blob/main/docs/exp20b_protocol.md) · [Raw smoke evidence](https://github.com/mbzuaiciao/rl-reasoning-lab/blob/main/experiments/results/exp20b_preflight.json) · [Integrity audit](https://github.com/mbzuaiciao/rl-reasoning-lab/blob/main/experiments/results/exp20b_audit.json)

**BLOCKED at runtime preflight.** Effective KV caching works, but the
prespecified conservative projection exceeds the 1,800-second production limit.
The three non-production probes finished in **198.209 seconds**,
within the 300-second smoke cap. **No production graph was sampled.** Stop here:
no retry, sweep, further sampling, training or Stage 2 followed.

## Measured cache behavior

Reuse the exact local SmolLM3-3B revision
`a07cc9a04f16550a088caea529712d1d335b0ac1`, tokenizer, CPU FP32, four threads,
SDPA, deterministic algorithms and template/date settings from EXP-020. Existing
checkpoint hashes and runtime equality passed before loading. No weights,
dependencies or other model files were downloaded. Model loading took
20.119 seconds; peak smoke process RSS was 11.62 GiB.
The implementation/protocol/fixture freeze was committed as `240cb6f` before
smoke inference, and all original scientific files still match their hashes.

The small production adapter passes `use_model_defaults=False, use_cache=True`
explicitly to resolution and generation, and rejects any resolved configuration
that differs from the request. It delegates production sampling to the original
unchanged sampler. The original checkpoint default is still False; it is not
edited. Correcting only the flag is insufficient, so smoke hooks inspect actual
forward calls and cache state.

All probes used one separate non-graph object-list prompt, padded before
inference to 233 tokens, the longest production prompt. The fixed lengths were
forced with `min_new_tokens=max_new_tokens` in smoke only; these are performance
probes with length stops by design, not outcome-reward samples.

| Smoke seed | Generated / forced cap | Wall time | Actual KV reuse | Final cached sequence length |
| --- | --- | --- | --- | --- |
| 290001 | 8/8 | 13.247 s | Yes | 240 |
| 290002 | 64/64 | 23.966 s | Yes | 296 |
| 290003 | 256/256 | 139.903 s | Yes | 488 |

All **328 forward traces** contain three full 233-token prefills followed by
**325 single-token incremental forwards**. Each incremental call receives the
same past-cache object as the previous output, all 36 layer caches grow by one,
and the first cached key/value prefix fingerprints remain unchanged. Resolved
`use_cache=True` is recorded for every probe. The final cache excludes the last
sampled token, which is not forwarded again, hence length `233 + cap - 1`.

The installed SmolLM3 code supports DynamicCache updates in all attention layers,
including layers without rotary embeddings; this pinned configuration uses full
attention. No model-specific cache limitation appeared in these probes. This
matches the [Transformers cache interface](https://huggingface.co/docs/transformers/v4.57.1/cache_explanation).
No static cache, alternate backend, batching, dtype change or optimization sweep
was attempted.

## Production-budget gate

| Prespecified projection input | Measured/fixed value |
| --- | --- |
| Worst observed prefill | 8.684027 s |
| Slowest observed decode cost, including sampling/hook overhead | 0.651905 s/token |
| Model load | 20.119 s |
| Extra fixed overhead / safety multiplier | 60 s / 1.25 |
| Full-cap projection: 192 × 256 generated tokens | **42217.306 s (11.73 h)** |
| Context only: 7 × 64 + 1 × 256 tokens per eight-response group | 15932.511 s (4.43 h) |
| Required full-cap projection | At most 1,800 s |

The frozen formula budgets all 192 calls at the maximum observed prefill cost,
the slowest per-token cost, and 256 generated tokens per response, then adds
headroom and overhead. It deliberately repeats cold/worst observed timings and
includes smoke-hook overhead; **these are conservative planning estimates, not
measured production runtimes or guarantees**. Even the contextual shorter-workload
scenario is over budget. That scenario cannot relax the preregistered gate.

Cache validation passed; the runtime projection gate failed. Per Issue #29,
production was therefore not started. A production-attempt lock or production
output does not exist. The same issue's GO/NO-GO reward gate remains unevaluated.

| EXP-020B production band | Complete groups / planned | Mixed groups | Reward variance, path success and parseability |
| --- | --- | --- | --- |
| Depth 2 | 0/8 | Not measured | Not measured |
| Depth 4 | 0/8 | Not measured | Not measured |
| Depth 6 | 0/8 | Not measured | Not measured |

Production totals: **0/24 complete groups, 0/192 completions**. Do not classify the
smoke object-list text as malformed graph responses or use it as a reward sample.
Do not pool with EXP-020, which remains INCONCLUSIVE at 19/192 responses and
2/24 complete groups. A future authorized rerun using the same graphs/seeds would
be corrective work, not independent replication; cache/device changes may alter
numerical sampling outcomes. Nothing here establishes RL efficacy or lack of it.

## Concrete GPU recommendation, requiring separate approval

Recommend a separate **inference-only Kaggle T4x2 notebook**, using one of its
16 GB T4 GPUs and leaving the other unused. Kaggle's
[hardware announcement](https://www.kaggle.com/product-announcements/735239)
identifies that option. Retain the same cached pinned weights, 24 fixtures,
rendered prompts, seed order, single-sequence sampling, explicit dynamic cache
controls and reward gate. First repeat a separately frozen cache/throughput
preflight; launch one production pass only if the newly approved runtime meets
its resource gate. Do not upload weights or allocate a notebook without approval.

To retain FP32, backbone tensors alone require about **12.30 GB decimal** before
KV state, logits, allocator/workspace and framework memory. A 16 GB GPU fit and
throughput are unmeasured. The separate proposal may instead request explicit
approval for FP16 (about **6.15 GB** backbone storage); that would change the
runtime/dtype and must be approved and frozen independently. No GPU job, dtype
change, upload, training or Stage 2 is authorized or performed here.

## Integrity and verification

Raw outputs/token IDs and full forward traces are saved in separate JSON and
incremental JSONL files. Audit recomputes cache proofs, full effective settings,
projection arithmetic, journal equality and token-to-text decoding using only
the existing tokenizer. It adds zero model forwards. Original EXP-020 protocol,
fixtures, prompts, source, result/status, partial/final freezes and raw journal
remain byte-identical. The new protocol/source freeze is
`experiments/exp20b/freeze.json`; final output/report/UI hashes are recorded in
`experiments/exp20b/artifacts.sha256`.

Do not rerun smoke or production: the exclusive preflight-attempt record prevents
another smoke test, and the blocked receipt prevents production. Validation and
responsive inspection results are recorded after final checks.
