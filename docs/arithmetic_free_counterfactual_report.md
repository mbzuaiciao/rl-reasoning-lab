# Arithmetic-free statistical counterfactual pilot

December 1, 2026 · [Issue #88](https://github.com/mbzuaiciao/rl-reasoning-lab/issues/88).

**NO-GO under the frozen feasibility rule.** All **96/96** responses returned in **547.667 seconds (9m08s)**, within the 900-second limit. All were valid, with **M=96/96, D=J=I=77/96 (80.21%)**. Both D and H vary in **9/24** groups, but **zero groups/families** have an equal-D valid-response pair distinguished by M/H. Applicable-method selection saturates; H is exactly `(1+D)/2` and provides no additional within-group ranking. Preserve the negative finding and stop for investigator review.

## Frozen design and provenance

Continued checkpoint `7aad109` without repeating the earlier research review. The persistent RLVR worktree was clean and current with main `0265773`; the checkpoint remains intact on `codex/rlvr-issue88-counterfactual`. No repository AGENTS.md appeared on the resumption check; the completed ancestor/instruction review is recorded in the checkpoint. PRs #83/#85, their scorers, results and NO-GO decisions remain unchanged. No Fisher-R1 or shared frontend/status changes.

**Commit `13a7491790781260d6d3700c0e7c4c8c877b1de9` froze the protocol before inference.** The [protocol](arithmetic_free_counterfactual_protocol.md), [fixture](../experiments/arithmetic_free_counterfactual/fixture.json), [freeze hashes](../experiments/arithmetic_free_counterfactual/freeze.json) and focused tests fix the 24 exact prompts, two supplied candidate p-values, method/decision oracles, M/D/J/H/I definitions, syntax, seeds, interleaved call order, deadline and gates. The runner checks the frozen files against both local bytes and their committed HEAD bytes before any model startup. No scientific settings were changed after freeze.

Exactly eight development-only families, four discordant and four concordant, each have original, relevant design-switch and irrelevant context-renaming variants. The family is the unit; 24 prompts and 32 matched slots are dependent observations. The applicable procedure is explicit: distinct independent groups with equal population variance versus the same units measured twice in iid Gaussian pairs. Candidate order is crossed with original method within both classes and preserved across each triplet. Candidate p-values are all >.015 from .05. Independent scenarios explicitly identify paired candidates as hypothetical inappropriate analyses. No model arithmetic, explanation or tools are required.

The existing qualified Python reference formulas and the **unmodified** base-R `t.test` source independently agree on all 16 candidate calculations and the constructed displayed summaries: maximum absolute input/output discrepancy **1.42e−14**, below 1e−8. The retained original 13-fixture qualification also passes. [Raw vectors, R inputs/outputs and provenance](../experiments/arithmetic_free_counterfactual/reference-check/) are retained. This admission verifies the small fixture, not statistical generalization or a model's hidden reasoning.

Strict syntax accepts exactly four method/decision strings after stripping surrounding whitespace. M is applicable-method correctness, D final-decision correctness, J=M×D, H=(M+D)/2, I consistency with the selected candidate's supplied p. Invalid outputs receive M=D=J=H=0, I unavailable. D and H are illustrative terminal rewards; counterfactual comparisons are evaluation only. The old numerical precision/JSON contract is untouched.

## Single bounded local execution

The [execution receipt](../experiments/arithmetic_free_counterfactual/observed/receipt.json) verifies the cached model SHA-256 and revision, llama.cpp build `2a66703`, executable digest, CPU-only flags and pre-inference freeze commit. Native template/tokenization admission took **7.166 seconds** including startup/hash checks. All 24 prompts have **282–303 tokens**, comfortably within 1024 with the 24-token cap. No smoke decode was needed or performed. Four threads for generation and prompt processing, device none, zero GPU layers and no operation offload were requested; the server log reports four threads, one slot and 1024 context.

The sole run returned **603 generated tokens** and evaluated **28,112 prompt tokens**. All responses stopped at native EOS; zero token-cap stops, context truncations, missing responses, resamples or repairs. Every response's resolved generation settings match temperature .8/top-p .95 (within float serialization), top-k 0, sampler order temperature then top-p and max 24 tokens, with the frozen seed, no grammar or custom stop. An inactive default min-p value appears in backend metadata but min-p is absent from the active sampler list. Full prompt-token counts match fresh evaluation on all 96 calls, with prompt caching disabled. Reasoning was disabled through the native template/server flag, not by removing text afterward.

The owned local server was killed at normal run teardown; its receipt records release and the PID was confirmed absent. The complete wall interval including cleanup was **547.667 seconds**. No further inference, model download, GPU allocation, browser, cloud service, paid API, training or dependency installation occurred. All results, including the 19 incorrect decisions, are retained in [raw JSONL](../experiments/arithmetic_free_counterfactual/observed/responses.jsonl) with exact prompt/rendered text, output, seeds, token IDs/counts, resolved settings, M/D/J/H/I, validity and stop metadata; the [server log](../experiments/arithmetic_free_counterfactual/observed/server.log) is preserved.

## Fixed gates and reward distinctions

| Frozen gate | Observed | Outcome |
|---|---|---|
| All 96 returned; no infrastructure failure | 96, complete | Pass |
| At least 87 valid | 96/96 | Pass |
| J 20%–90% of planned 96 | 77/96 = 80.21% | Pass |
| At least 6 nonconstant D groups | 9/24 | Pass |
| At least 6 nonconstant H groups | 9/24 | Pass |
| At least 4 equal-D/M-distinguished groups across at least 3 families | 0 groups, 0 families | **Fail** |

All M values equal 1. Consequently J=I=D, and H takes only .5 (D=0) or 1 (D=1). H's group mean is `.5+.5*mean(D)`; centered H is exactly half centered D and has identical ordering. No hybrid distinction reflects better applicable evidence or format: there are no such distinctions, despite some conclusion variability. M saturation, rather than invalid syntax or a failed backend, defeats the additional-signal gate. H assigns .5 to each of the 19 wrong decisions.

The [replay evaluation](../experiments/arithmetic_free_counterfactual/observed/evaluation.json) contains every per-prompt M/D/J/H/I vector, each nonconstant flag, all equal-D pair checks and every family/matched-slot comparison. D vectors below are in slots 1–4. For every vector H is its elementwise `(1+D)/2`; all M vectors are `[1,1,1,1]`, J/I equal D, all formats are valid and all stops EOS.

| Family | Original D | Relevant D | Irrelevant D |
|---|---|---|---|
| f01 | 1,1,1,1 | 0,1,1,1 | 1,1,1,1 |
| f02 | 1,1,1,1 | 1,1,1,1 | 0,0,1,1 |
| f03 | 1,1,0,1 | 1,0,0,1 | 1,1,0,1 |
| f04 | 1,0,1,0 | 0,1,0,0 | 0,0,0,0 |
| f05 | 0,1,1,1 | 0,1,0,1 | 1,1,1,1 |
| f06 | 1,1,1,1 | 1,1,1,1 | 1,1,1,1 |
| f07 | 1,1,1,1 | 1,1,1,1 | 1,1,1,1 |
| f08 | 1,1,1,1 | 1,1,1,1 | 1,1,1,1 |


## Family and counterfactual behavior

Each family contributes four matched slots. All **32/32 relevant method switches** are correct, and method is preserved in **32/32 irrelevant comparisons**. Relevant two-variant joint correctness and the correct conclusion relation coincide here because every method is correct. Irrelevant invariance requires both method and conclusion unchanged; it does not by itself establish correctness.

| Family | Class | Relevant: correct method change /4 | Relevant: correct conclusion relation and joint both /4 | Irrelevant: correct and invariant /4 | Irrelevant: wrong but invariant /4 |
|---|---|---:|---:|---:|---:|
| f01 | discordant | 4 | 3 | 4 | 0 |
| f02 | discordant | 4 | 4 | 2 | 0 |
| f03 | discordant | 4 | 2 | 3 | 1 |
| f04 | discordant | 4 | 0 | 0 | 2 |
| f05 | concordant | 4 | 2 | 3 | 0 |
| f06 | concordant | 4 | 4 | 4 | 0 |
| f07 | concordant | 4 | 4 | 4 | 0 |
| f08 | concordant | 4 | 4 | 4 | 0 |

| Family class | Relevant: correct method change | Relevant: correct conclusion relation / joint both | Irrelevant: invariant | Irrelevant: correct and invariant | Irrelevant: wrong but invariant |
|---|---:|---:|---:|---:|---:|
| Discordant (4 families ×4 slots) | 16/16 | 9/16 | 12/16 | 9/16 | 3/16 |
| Concordant (4 families ×4 slots) | 16/16 | 14/16 | 15/16 | 15/16 | 0/16 |
| All eight families | 32/32 | 23/32 | 27/32 | 24/32 | 3/32 |

Raw conclusion changes alone give a less reassuring picture: discordant relevant switches change the reported decision in 11/16 slots, but only 9/16 are jointly correct; two switch between wrong conclusions. Concordant relevant switches preserve the decision in 15/16, but only 14/16 are jointly correct; one preserves a wrong conclusion. Irrelevant renaming changes the decision in 5/32 slots despite preserving method in every slot. Among the 27 invariant irrelevant comparisons, three preserve wrong conclusions (f03 slot 3; f04 slots 2 and 4). These descriptive counts must not be called independent pairs or causal effects.


## Interpretation and limits

This arithmetic-free task elicits reliable selection of the explicitly applicable method in the observed sample, but imperfect application of a supplied p-value to a binary conclusion. With the correct method selected every time, all **19 decision errors also violate supplied-p/decision consistency**. They are not formatting or numerical reporting-precision failures: no number is generated and all responses satisfy the exact syntax. For example, all four f04 irrelevant responses correctly select pooled_t yet say fail_to_reject despite its supplied p=.017391. The data cannot establish whether attention, candidate confusion or another hidden mechanism caused these errors.

The model responds correctly to the design-relevant method change, while conclusion consistency is weaker and some irrelevant wording changes affect conclusions. Nonetheless, M is already saturated, so the proposed hybrid supplies exactly the same ordering as binary decision reward. This is a different saturation failure from #84: there is binary decision variation, but no additional observed method-credit variation. The fixed rule therefore rejects prospective qualification under this pilot; no reward tuning, new tasks or extra sampling follows.

Eight deliberately authored development families, four sampled responses per prompt and shared matched-slot seeds cannot establish population performance, statistical significance, causal counterfactual effects, trainability or RL benefit. Shared design wording and explicit supplied procedures constrain generalization; context renaming tests a narrow nuisance change. Matched seeds do not make independent experimental units. This quantized Qwen3.5 checkpoint is an operational choice, not a controlled comparison to PR #83's FP16 Qwen3. Correct selected reports do not establish faithful hidden reasoning.

H can give partial credit to a wrong conclusion and rewards method correctness independently of D. In concordant families, a wrong procedure can still earn D=1 and I=1; these are intentional opportunities for an applicable-method distinction. M and D are dependent, and J/H do not enforce a reasoning process. No rewards, gates, prompts or weights were tuned after observing responses. The descriptive GO/NO-GO rule is an investigator heuristic, not sufficient qualification for training. **Stop for investigator review; no automatic follow-on experiment.**

## Reproduction and validation

Use the existing CPU environment; no installation or new inference is needed to reproduce the saved evaluation:

```sh
python -m experiments.arithmetic_free_counterfactual.preflight
python -m pytest tests/test_arithmetic_free_counterfactual.py tests/test_statistical_verifier.py -q
python -m experiments.arithmetic_free_counterfactual.evaluate experiments/arithmetic_free_counterfactual/observed > /tmp/issue88-evaluation.json
cmp /tmp/issue88-evaluation.json experiments/arithmetic_free_counterfactual/observed/evaluation.json
ruff check experiments/arithmetic_free_counterfactual tests/test_arithmetic_free_counterfactual.py
ruff format --check experiments/arithmetic_free_counterfactual tests/test_arithmetic_free_counterfactual.py
git diff --check
```

**104 focused CPU tests pass**, including all four legal responses, invalid cases without repairs, family balance/transformations, independent references, perfect-output saturation, a synthetic GO control, wrong-but-invariant comparisons and incomplete-run classification. These synthetic controls are evaluator checks, never pooled with model outputs. Ruff and Node syntax checks pass. The freeze and final artifact manifests preserve historical/source identity. The completed one-shot run must not be repeated to improve its result. User manages Codex allowance; no credit purchase, refill or reset was invoked.
