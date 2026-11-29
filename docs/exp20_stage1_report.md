# EXP-020 · Stage 1 reward-signal results

[Issue #27](https://github.com/mbzuaiciao/rl-reasoning-lab/issues/27) · [Original protocol](https://github.com/mbzuaiciao/rl-reasoning-lab/blob/main/docs/exp20_reward_protocol.md) · [Approved runtime addendum](https://github.com/mbzuaiciao/rl-reasoning-lab/blob/main/docs/exp20_stage1_protocol.md) · [Raw results](https://github.com/mbzuaiciao/rl-reasoning-lab/blob/main/experiments/results/exp20_stage1.json)

**INCONCLUSIVE.** The single approved bounded run ended with
**2/24 complete groups and 19/192 saved completions**.
Stop reason: `TimeoutError: Frozen 1,800-second model-load + sampling deadline reached`. No retry, resume, extra sampling, training or
Stage 2 followed. The pre-inference freeze is commit `b3fe9f33898f0da8e0eb4c4eb56e8ee906b3e34e`.

## Gate and measured outcomes

| Measure | Recorded result |
| --- | --- |
| Saved complete-path successes | 8/19 |
| Mixed-reward groups among complete groups | 2/2 |
| Parseable responses | 17/19 |
| Malformed responses | 2/19 |
| Token-limit stops | 1/19 |
| Final-answer correctness, diagnostic only | 17/19 |
| Valid-prefix edges, diagnostic only | 27/38 required backbone edges across saved rows |
| Attempted generation slots | 20/192 |
| Prompt / generated tokens on saved rows | 3,515 / 574 |
| Timed execution | 1800.012 seconds, including 5.710 seconds model load/prompt preparation |
| Peak process RSS during execution | 12.02 GiB |
| Training steps | 0 |

The unchanged gate requires **24 complete groups, at least 8/24 mixed groups,
at least 4/8 mixed groups in one band, and 144/192 parseable completions**.
Incomplete execution is INCONCLUSIVE, even if the observed subset looks uniformly
successful or unsuccessful. Missing groups are not failures and do not support
GO or NO-GO. These pragmatic thresholds are pilot decisions, not universal GRPO
requirements.

| Shortest depth | Complete groups | Mixed / complete groups | Successes / saved responses | Parseable / saved | Capped / saved |
| --- | --- | --- | --- | --- | --- |
| 2 | 2/8 | 2/2 | 8/19 | 17/19 | 1/19 |
| 4 | 0/8 | Not sampled | Not sampled | Not sampled | Not sampled |
| 6 | 0/8 | Not sampled | Not sampled | Not sampled | Not sampled |

## Groupwise reward signal

Population variance and standardized advantages use the unchanged frozen scorer
and `(r - mean) / (population_sd + 1e-8)`. Constant groups have zero advantages.
The raw JSON retains each advantage vector and every raw completion/token ID,
parsed path, reward, prefix diagnostic, stop, seed, prompt hash and elapsed time.
Only groups with eight responses count toward the gate; partial-group statistics
are descriptive and do not count as complete.

| Graph | Successes / saved draws | Population reward variance | Mixed observed outcomes | Group state |
| --- | --- | --- | --- | --- |
| d2-01 | 5/8 | 0.234375 | Yes | Complete |
| d2-02 | 3/8 | 0.234375 | Yes | Complete |
| d2-03 | 0/3 | 0.000000 | No | Partial |

| Failure category, including success | Count / saved responses |
| --- | --- |
| illegal_or_disconnected | 7/19 |
| incomplete_path | 2/19 |
| malformed | 2/19 |
| success | 8/19 |

The two complete groups had 5/8 and 3/8 successes, each with population
variance 0.234375. Their standardized advantages have both signs. This is a
local observed reward mixture, but the incomplete experiment cannot clear the
pilot gate. The third group has only three saved failures and zero observed
variance; this partial group does not enter the mixed-group count.

For example, seed 200002 emitted two individually legal but disconnected edges,
`J->W; S->N`, and the correct final label `O`; it earned zero reward. Seed 200005
began with a dead-end branch, then produced extra explanatory text and reached
256 tokens after 781.426 seconds (43.4% of the total wall budget); it was malformed
and earned zero. Seed 200016 emitted only `T->Y` while answering `K`, so its
incomplete path earned zero despite the correct final-answer label. The active
20th slot (`d2-03`, seed 200019) did not return a completion before the deadline.

## Checkpoint verification and runtime deviation

The user approved only the missing first SmolLM3-3B shard at revision
`a07cc9a04f16550a088caea529712d1d335b0ac1`. A disk check found 93.50 GB free;
the sole weight download was 4.97 GB. Both shard SHA-256 hashes and sizes match
upstream LFS metadata. Cached tokenizer, template, config and index match the
pinned upstream Git blobs. All indexed tensors are present. No other model or
dependency was downloaded. The [download receipt](https://github.com/mbzuaiciao/rl-reasoning-lab/blob/main/experiments/exp20/download_receipt.json)
and model manifest preserve the checks.

A separate load-only preflight successfully loaded all 3,075,098,624
parameters as `SmolLM3ForCausalLM`, CPU FP32, with no missing/unexpected/mismatched
keys and zero trainable parameters. It performed no forward or generation calls.
Then the full source/runtime/prompt freeze was committed before this single run.
The original fixture, seeds, prompt, strict scorer, thresholds, blocked raw JSON,
partial freeze and [original preflight report](https://github.com/mbzuaiciao/rl-reasoning-lab/blob/main/docs/exp20_reward_report.md) remain unchanged.

**Protocol deviation:** the frozen requested `GenerationConfig` says
`use_cache=True`, but Transformers 4.57.6 merges checkpoint-specific defaults
when an explicit value equals the library default. The checkpoint config says
`use_cache=False`; the execution log warns that this overrides the request.
A separate configuration-only replay reproduced exactly this one difference,
without loading model weights or generating more samples. Its complete resolved
configuration and library-source hash are in `runtime_resolution.json`.

The frozen runner was left untouched after sampling began. Every result was
retained and the original deadline was enforced. Per-call KV caching was therefore
**off**, despite the intended setting; full-prefix recomputation is expected to increase
decoding cost; no cached comparison was run. This run does not validate the intended cached runtime's
throughput or feasibility. Temperature, top-p, top-k, token cap, seeds, prompt,
non-thinking template and reward criteria were unchanged. No second run was made
to correct or improve the result. Sampling resolution should have been checked
during preflight; the stored requested configuration alone was insufficient.

## Interpretation and limits

This is a development-only observation from one pretrained checkpoint, with eight
draws per group and eight designed/relabelled graphs per difficulty band. The
fixed fixture-order prefix is not representative of unsampled bands. Partial
groups and a potentially unfinished active generation are preserved separately;
no unreturned tokens or outcomes are invented. The journal was flushed after each
saved completion, and the final JSON preserves the active slot when interrupted.

Eight draws provide a noisy picture of a graph's success probability: a constant
observed group does not imply a constant underlying reward distribution. Shared
topologies and repeated prompts also prevent treating all saved draws as
independent task samples. No generalization interval or RL efficacy claim is
justified. Final-answer correctness can be satisfied by copying the displayed
goal; only a connected legal start-to-goal path earns the binary reward. Emitted
paths are observable traces, not proof of internal reasoning. Valid-prefix
diagnostics count legal contiguous edges, including dead-end branches; they
do not imply progress toward the goal.

EXP-011/012 retain their Qwen2.5-0.5B reward-floor and adapter no-go conclusions.
EXP-018/019 retain their inference-feedback no-go conclusions. Phase 10's
simulated treatment profiles do not establish pretrained LLM improvement. The
Transformers/PEFT/TRL Kaggle route remains documentation-based; GPU training
feasibility is unmeasured. No SFT, PPO, GRPO, optimizer, cloud job or paid API ran.
Stop this issue at the recorded decision; any correction or further experiment
requires separate authorization.

## Integrity and verification

Replay recomputes every strict reward/path, token-to-text decode, prompt/output
hash, sample order, token count/stop and group summary, and checks the JSONL
journal against the final JSON. It uses saved data and the existing tokenizer
only. The original blocked preflight remains at
`experiments/results/exp20_reward_feasibility.json`; the new run uses
`experiments/results/exp20_stage1.json` and `.jsonl`.

```bash
UV_CACHE_DIR=/tmp/exp20-uv-cache uv run --offline --no-sync python \
  experiments/exp20_stage1.py replay --output experiments/results/exp20_stage1.json
UV_CACHE_DIR=/tmp/exp20-uv-cache uv run --offline --no-sync python -m pytest -q
UV_CACHE_DIR=/tmp/exp20-uv-cache uv run --offline --no-sync ruff check .
cd frontend
npm test
npm run check
npm run build
```

**Do not rerun inference.** The attempt lock intentionally prevents another run.
Replay passed for all 19 saved responses with zero additional inference calls.
All **178 Python tests** pass, including the run/journal/replay controls; Ruff
lint and changed-Python formatting pass. The 11 frontend tests, Astro checks and
production build pass. Visual inspection passed at 1440 × 1000 and 390 × 844 in light and dark
themes; long inline artifact paths wrap and wider tables scroll within their
containers. GPU feasibility remains unmeasured; no extra model inference was used
for verification.

The original `artifacts.sha256` is preserved as the manifest for commit
`e4bcdd7`; its source/UI/README entries describe that historical commit, not the
updated frontend. The replay artifact verifies every original manifest entry
against that commit. Current data/protocol/source pins verify against the Stage 1
freeze, and current report/UI/result hashes are in `stage1_artifacts.sha256`.
