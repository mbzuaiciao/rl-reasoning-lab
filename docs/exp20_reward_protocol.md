# EXP-020 · Stage 1 reward-signal protocol

[Issue #27](https://github.com/mbzuaiciao/rl-reasoning-lab/issues/27) · [Report](exp20_reward_report.md)

**Preflight endpoint: BLOCKED.** This commit freezes the development fixture, prompt,
parser and group diagnostics only. No model is selected for inference. A complete
model/runtime manifest must be approved, verified and committed before sampling.
The offline runner deliberately has no inference mode. Do not interpret this
candidate protocol as permission to download weights, switch models or train.

## Prior evidence and scope

Read README, Phase 10's report, research plan and capstone driver; EXP-011's
preflight, warm-start and depth diagnostic reports/code; EXP-012's report/runner;
and EXP-018/019's protocols, reports, navigation runners and replay correction.
No repository or ancestor AGENTS.md was found; the local Codex AGENTS.md is empty.
Phase 10's driver simulates treatment profiles; its figures are not measurements
of pretrained LLM RL. EXP-011/012's Qwen2.5-0.5B reward-floor and adapter stopping
findings remain unchanged. EXP-018/019's Qwen3.5 GGUF feedback no-go findings concern
inference-time navigation, not weight updates.

This pilot would ask whether **eight outcomes for the same graph** provide a
useful GRPO reward mixture with a trainable pretrained instruction model. It is
not a replication of EXP-012's one-sample-per-graph batch comparison. The emitted
path is an observable trace, not evidence of the model's internal reasoning.

## Candidate checkpoint and approval boundary

Recommend `HuggingFaceTB/SmolLM3-3B`, revision
`a07cc9a04f16550a088caea529712d1d335b0ac1`, Apache-2.0, with tokenizer and
`chat_template.jinja` from that revision. Its cached configuration specifies
`SmolLM3ForCausalLM` and BF16 weights. Only shard 2 is available locally.
The [pinned model card](https://huggingface.co/HuggingFaceTB/SmolLM3-3B/blob/a07cc9a04f16550a088caea529712d1d335b0ac1/README.md)
describes Transformers support and optional non-thinking operation. This is a
recommendation, not a silent selection or a successful model load.

Request approval to obtain the missing first safetensors shard and license/model
card at this exact revision into an approved local directory. After approval,
verify all shard digests against upstream LFS metadata, and commit a complete
manifest including tokenizer, template, generation/EOS configuration, license,
weight hashes and exact runtime versions. Decide and pin the template's
non-thinking setting before any graph decode; record the exact rendered prompts.
Proposed local inference: existing Torch 2.15.0 / Transformers 4.57.6, FP32 CPU,
four threads, offline, `trust_remote_code=False`, no adapters, no gradients.
Do not install TRL for this pilot. If runtime support or memory fails, stop;
do not switch checkpoints or tune the prompt.

A later, separately authorized Kaggle path is architecturally plausible:
Transformers' causal model, PEFT LoRA on attention projections, and TRL
`GRPOTrainer` with a custom binary reward and `peft_config`.
[TRL documentation](https://huggingface.co/docs/trl/grpo_trainer) supports that
interface; [PEFT documentation](https://huggingface.co/docs/peft/v0.22.0/package_reference/lora)
describes LoRA adapter configuration. Prefer a T4-compatible FP16 or separately
validated quantized path, serial short generations and activation checkpointing.
Three billion FP16 parameters alone require roughly 6 GB decimal before
activations, KV cache, logits and optimizer state. This is a planning estimate,
not a memory measurement or guarantee of fitting. Two GPUs do not automatically
pool memory. Kaggle's [P100 retirement announcement](https://www.kaggle.com/product-announcements/735239)
points to T4x2 as an alternative. No Kaggle session, GPU allocation, adapter
construction, backward pass, optimizer or training job is authorized here.
Version compatibility and actual GPU feasibility remain unmeasured.

## Frozen development fixture

`experiments/exp20/graphs.json` is authoritative. Regenerate with
`make_fixture()` in the runner; verify with `check_fixture()`. Use graph RNG seeds
20002, 20004 and 20006, one advancing stream per band. Eight graphs each have
shortest start-to-goal distance 2, 4 or 6. Reuse `GraphTraversalTask` for a backbone
and one disconnected distractor edge; add a distinct two-edge dead-end branch
from every nonterminal backbone node. Thus each backbone decision has out-degree
2, dead-end branch middles have degree 1, and goal/sinks have degree 0. There are
3d+3 nodes and 3d+1 edges per graph. All edge presentation orders and labels are
seeded. Independent BFS verifies reachable goals, exact shortest depths and no
shortcuts; strict verification accepts all 24 oracle paths. Nontrivial legal
alternatives can fail to reach the named goal.

Reject repeated full backbone paths against EXP-011's mechanically regenerated
split identities and EXP-012's deterministic pilot identities, and within this
fixture. Historical graphs are disjoint-chain topologies; these branched edge
sets cannot be identical. EXP-018/019 use cyclic navigation topologies. No
historical held-out example is decoded, evaluated or used for prompt selection.
These 24 graphs are development-only forever, including after any later approval;
future held-out evaluation must use separately generated, reserved data.

## Fixed prospective sampling contract

After a complete approved model manifest and runner are committed, run exactly
one fixture-order pass with eight independent stochastic completions per graph,
192 maximum. Seeds are `200000 + 8 * zero_based_graph_index + zero_based_sample`.
Use the exact stored messages, a single response per call, temperature 0.8,
top-p 0.95, top-k 0, repetition penalty 1, no beam search, no cross-call state,
256 generated tokens maximum including EOS, and no prompt truncation.
Reset the sampling RNG for every call. Do not constrain generation with a path
grammar. Do not sample even a graph smoke prompt before the freeze commit.
A prospective runner must enforce one 1,800-second wall deadline covering model
load and sampling; timeouts/errors retain partial data, with no resume or retry.
This deadline is an additional resource cap, not a measured runtime prediction.
No tuning, exclusions, replacement samples, prompt edits, second run or expansion
is allowed after results are viewed, regardless of gate outcome.

Reuse EXP-011's anchored two-line grammar (`R: X->Y; Y->Z` then `A: Z`) and
`TraceEvaluator`. Reward is **1 only for a parseable complete connected legal path
from Start to Goal with a matching final answer**, otherwise 0. No answer-only
fallback; no partial or shaped reward; no learned verifier. Strip surrounding
whitespace only. Store parsed edges even if disconnected; `parsed_path` is their
candidate node sequence and must be interpreted with the legality diagnostics.
Separately record final-answer correctness, valid-prefix edge count, failure
category, EOS/token-limit stop, cap/truncation flag, exact raw text, token IDs,
prompt/generated token counts, rendered prompts, seed and elapsed seconds per
call. A capped but complete legal response is scored by the same rule and also
flagged; a missing path receives zero. Diagnostics never become rewards.

## Group statistics, gate and stopping rule

For each graph report success count/8, population reward variance and advantages
`(reward - group_mean) / (population_sd + 1e-8)`. Constant groups have exactly zero
advantages. Retain partial-group diagnostics but only groups with all eight rows
count as complete. Report overall success, malformed and cap rates with their
actual denominators; mixed-group counts/fractions by depth and overall. Report
all failure categories and descriptive uncertainty: with only eight samples per
graph and eight graphs per band these are noisy conditional pilot estimates,
not independent evidence across all 192 rows or estimates of generalization.
No statistical significance or RL efficacy claim follows from this gate.

GO requires **all 24 groups complete, at least 8/24 mixed groups, at least 4/8
mixed groups in one difficulty band, and at least 144/192 (75%) parseable
completions**. These pragmatic thresholds are prespecified pilot decisions, not
universal GRPO requirements. Before sampling: BLOCKED if preflight cannot pass.
After any sampling: INCONCLUSIVE if incomplete; otherwise NO-GO if any gate fails.
Stop after the single run regardless of result. GO permits only recommending a
separately approved Stage 2 comparison of base, rejection-sampling SFT and GRPO
with matched inference budgets. No Stage 2, SFT, PPO, GRPO, curriculum, reward
shaping, recursive improvement or further experiments are part of this issue.
