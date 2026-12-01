# Arithmetic-free statistical counterfactual pilot — frozen protocol

December 1, 2026 · [Issue #88](https://github.com/mbzuaiciao/rl-reasoning-lab/issues/88). Prospective development-only inference feasibility. Preserve PRs #83/#85 and their NO-GO conclusions. No comparison estimating an RL effect, faithful reasoning or novelty; Fisher-R1 remains independent.

## Fixture and reference admission

Exactly eight authored families, each with original, relevant-design-switch and irrelevant-renaming prompts: **24 permanently development-only prompts**. The unit is the family, not 24 independent tasks. See [fixture.json](../experiments/arithmetic_free_counterfactual/fixture.json) for exact texts, displayed inputs, supplied candidates and oracles. All use nX=nY=12, positive sample SDs 1, common positive marginal population variance and Gaussian assumptions. Independent groups explicitly have distinct units and no real pairing; paired data explicitly measure the same units twice, with iid nonsingular bivariate rows. A hypothetical paired result is explicitly inappropriate for independent groups.

| Family | Mean X / Y | Correlation | Original method | Candidate A | Pooled p | Paired p |
|---|---|---:|---|---|---:|---:|
| f01 | 10.7 / 10 | .8 | pooled | pooled | .100465 | .002775 |
| f02 | 19.35 / 20 | .8 | paired | paired | .125615 | .004471 |
| f03 | 31 / 30 | −.8 | paired | pooled | .022733 | .095132 |
| f04 | 38.95 / 40 | −.8 | pooled | paired | .017391 | .081563 |
| f05 | 51.8 / 50 | .3 | pooled | paired | .000222 | .000264 |
| f06 | 58.3 / 60 | .4 | paired | pooled | .000404 | .000225 |
| f07 | 70.2 / 70 | .5 | paired | paired | .629056 | .502787 |
| f08 | 79.75 / 80 | −.4 | pooled | pooled | .546569 | .615021 |

The first four are discordant (two each direction); the last four concordant (two both reject, two both fail). Original method is balanced overall and within these classes. Candidate order is crossed with original method within each class and held fixed throughout a triplet. No fixed answer-position rule solves these prompts. Original decisions are also 4/4 balanced. Relevant switches flip the method, with decision flipped only in discordant families; original/irrelevant variants preserve both. Irrelevant changes replace only the context name, preserving all numbers/design/candidate order. Families vary context and displayed means/correlation; the method wording is deliberately explicit and common, limiting any claim of broad linguistic generalization.

Two-sided candidate p-values come from the existing qualified sufficient-statistic formulas using exactly the displayed summaries. All are more than .015 from alpha=.05, and displayed rounding preserves their decisions. The small raw-vector fixture uses centered orthogonal 12-vectors with sample SD 1 to construct the same means, SDs and correlations. Each is passed separately to **the existing unmodified `reference.R` base-R `t.test` oracle** in already installed WebR 0.6.1 / R 4.6.0. Both methods' inputs/effect/SE/t/df/p and decisions must agree within the existing 1e-8 absolute reference tolerance. The pooled check ignores constructed row matching; it does not imply real pairs in independent scenarios. Existing qualification evidence is also rechecked. This is fixture arithmetic admission, not a sample of model responses. One initial pre-freeze numeric choice failed the p-margin assertion and was corrected before this final fixture, R check or any inference; no model-informed selection occurs.

## Response and rewards

Strip surrounding whitespace only. Exactly four valid strings: `paired_t reject`, `paired_t fail_to_reject`, `pooled_t reject`, `pooled_t fail_to_reject`. One ASCII space; no explanation, punctuation, fences, repair or internal whitespace normalization. A response must select a method and a conclusion; alpha=.05 and strict p<alpha define rejection. No arithmetic or tools are required from the model. This replaces the old precision/JSON task for this pilot only; historical scorers are unchanged.

M=correct applicable method, D=correct final decision, J=M×D, H=(M+D)/2, I=decision agrees with the supplied p of the **selected** candidate. D is baseline reward, H illustrative equal-weight hybrid terminal reward; M/J/I are diagnostics. Invalid text has M=D=J=H=0, I unavailable. No gate on I, no weight tuning, no pair-level training reward. An equal-D pair of valid responses with differing M/H is an applicable-method distinction, not a formatting distinction. H permits partial credit for a wrong decision, and I can be true for a coherently selected inappropriate procedure; neither proves faithful reasoning.

## Frozen execution

Use only cached `unsloth/Qwen3.5-4B-GGUF`, revision `e87f176479d0855a907a41277aca2f8ee7a09523`, `Qwen3.5-4B-UD-Q4_K_XL.gguf` SHA-256 `b252c5610a42ca82d20fe2a12813e9d069eed89292907e26c783eeb0bc961bc7`, llama.cpp **2a66703**. This different quantized checkpoint is an inexpensive operational choice, not a controlled comparison to #83's FP16 model. Verify current bytes and backend before model startup. Use existing EXP-014 local socket request/sampling code; no installation or model download.

Four CPU threads for prompt processing and generation, zero GPU layers, device none, operation offload disabled; offline private Unix socket, one slot, native checkpoint template, reasoning off, context 1024. Temperature .8, top-p .95, top-k 0, sampler order temperature then top-p, max 24 generated tokens. Disable prompt and idle-slot caching and send `cache_prompt=false` on every completion. Each call is stateless and attempted once. No grammar, custom stop or answer constraint beyond the written prompt. Native template application and tokenization for all 24 prompts must establish length+24≤1024 before sampling; health/template/tokenization admission needs no smoke decode, so **no smoke response is planned**.

Four distinct seeds per family: `880000 + 10*family_number + slot` for one-based family and slot; matched across triplet variants. Fixed interleaved order: slots 1–4 outermost, families f01–f08 next, variants original/relevant/irrelevant rotated left by `(zero_based_family_index + zero_based_slot) % 3`. **96 planned independent sampled calls**, with matched-slot comparisons descriptive, not independent causal pairs. No caching/resampling, task additions or gate-driven early success/failure expansion.

A single **900-second total wall limit starts before runtime verification/startup**, including model hashing/loading, prompt rendering, tokenization and sampling. Stop work at 898 seconds to reserve two seconds for teardown; a 900-second alarm kills the owned server. Startup admission is additionally limited to 60 seconds. Stop on time or infrastructure failure, save receipt/in-flight identity and partial raw responses, and never retry or substitute backend/model. Preserve each full returned response/metadata immediately in JSONL; missing outputs remain unobserved. Token-limit stops are reported and parsed strictly, not repaired. Context truncation or unexpected backend stop is an infrastructure failure after saving the returned output. Preserve negative findings.

## Evaluation and stopping decision

Report all per-response M/D/J/H/I, validity/format and model stop; per-prompt vectors; nonconstant D/H group counts; equal-D valid pairs distinguished by M/H and family coverage. For each family and matched slot compare original/relevant: both correct methods with method change; both correct decisions with expected change/invariance; joint correctness on both variants. Compare original/irrelevant joint correctness with unchanged method/decision, separately reporting wrong-but-invariant and correct-and-invariant outcomes. Invalid outputs do not count as invariant; absent comparisons are unavailable. Summarize eight families and discordance classes; no significance or population claims.

GO means only **considering a subsequent prospective qualification**, and requires all of:

- All 96 responses returned, with no infrastructure failure.
- At least 87 valid outputs.
- J over the planned 96 is 20%–90% inclusive (20–86 jointly correct responses).
- At least 6/24 nonconstant D groups and at least 6/24 nonconstant H groups.
- At least 4 groups across at least 3 families have an equal-D valid-response pair distinguished by M/H.

Complete run missing any gate = **NO-GO**; incomplete/infrastructure failure = **INCONCLUSIVE/BLOCKED**. All-success saturation is a valid negative outcome. These fixed investigator heuristics are neither power analysis nor sufficient trainability. Counterfactual behavior and substantive method distinctions are described, without tuning thresholds. No automatic follow-on on any result.

Before inference: focused tests, R admission, protocol/fixtures/oracle/rewards/order/seeds/runner and reused source dependencies are hashed in `freeze.json` and committed. The runner verifies local hashes equal both manifest and HEAD's committed bytes before inference. Afterward add the raw outputs, receipt, server log, replayable evaluation and concise report to a PR targeting main; stop for investigator review. No RL training, GPU, browser, cloud, paid API, new dependency/infrastructure, reward tuning, Fisher-R1 or shared frontend/status edits. User manages Codex allowance/refills; never purchase credits.
