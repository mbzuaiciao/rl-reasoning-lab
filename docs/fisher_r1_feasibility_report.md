# Fisher-R1 operational feasibility preflight

2026-11-29 (America/Los_Angeles). **REVISE — technical preflight attempted; the currently exposed Kaggle GPU option does not support the required native BF16 execution path.** No GPU was allocated and no smoke trajectory ran. This is an AI-assisted operational report, not completed human statistical review or benchmark evidence.

## Amended authorization

The investigator explicitly moved completed human statistical review from the preflight/smoke gate to the **scored-bank inference gate**. Technical preflight and at most eight separate, unscored development trajectories are now authorized without that review. Smoke tests operational feasibility only; they cannot support scientific conclusions about the frozen benchmark. No paid allocation, scored inference or training is authorized.

[Authorization v1.1.0](../experiments/fisher_r1_feasibility/authorization.json) supersedes v1.0.0 from [PR #38](https://github.com/mbzuaiciao/rl-reasoning-lab/pull/38). Its historical record is preserved in commit `6212ca4941b5e05b97a85f888a93bc1b313fdb6d`; that attempt stopped before technical preflight. The present investigation actually attempted preflight before submitting this report. No separate amendment-only PR was opened.

The existing investigator-signoff substitution and adjudication arrangement remain: the investigator may supply human statistical review and final signoff instead of a separate independent expert for this exploratory pilot; an explicitly identified AI assistant may provide a separate technical assessment, never independent human expert approval. Retain v2's two-reviewer, model-blinded judgments, evidence retention, symmetric rulings, disputed-case review and fixed 25% sample of undisputed judgments. Unresolved scientific disagreement or unavailable numerical verification remains pending. No completed review, credentials or adjudication are inferred from authorization.

Human statistical review remains **pending/not attested**. Before any scored-bank inference, require the dated investigator attestation covering all 32 designs/96 variants and v2, actual human reviewer/role and disposition of material scientific issues, plus future explicit scored-run authorization. The frozen pending register and contract flags are unchanged. This external authorization amendment changes no statistical criterion, task, reference answer, scoring rule or frozen byte.

All previously approved pins, BF16 precision, isolation requirements, sampling/cap settings, resource ceilings and stopping conditions remain. Current authority allows free compute only. No repeat approval is needed merely to attempt technically suitable preflight or the eight unscored trajectories.

## Evidence and first technical blocker

The [preflight receipt](../experiments/fisher_r1_feasibility/preflight.json) records observations and their limits; [public model metadata](../experiments/fisher_r1_feasibility/model_metadata.json) records small-file digests, exact resolved revisions and config summaries. It contains no weights, credentials or browser session URLs.

| Gate | Finding |
|---|---|
| Frozen bank and v2 integrity | **PASS.** Existing `python3 -m experiments.fisher_r1_contract_v2.scoring verify` exited 0: original 201 bank files, eight preparation sources, four v2 files, inventory and lineage checked. No reference recalculation. |
| Pinned Fisher revision | **PASS upstream resolution:** `May2222/Fisher-R1-7B@9da72c15ac1420737e6d1283d99a3b76138f7dc5`. |
| Pinned Qwen revision | **PASS upstream resolution:** `Qwen/Qwen2.5-Coder-7B-Instruct@c03e6d358207e414f1eca0bb1891e29f1db0e242`. Historical initialization-revision uncertainty remains disclosed and accepted. |
| Config/tokenizer metadata | **Partial pass.** Both declare Qwen2ForCausalLM, BF16, vocab 152064, 28 layers/28 query heads/4 KV heads, hidden size 3584 and context 32768. Tokenizer class, max length, special-token declarations and chat template match. Full vocabulary files, rendered prompts and live backend loading were not tested. |
| Current free Kaggle quota | Authenticated CLI returned GPU 0.00h used / 30.00h remaining, TPU 0.00h / 20.00h, refresh `2026-12-05T00:00:00+00:00`. Rounded quota values are not inference consumption measurements. |
| Current selectable accelerator | Authenticated Chrome editor, Settings → Accelerator: **None; GPU T4 x2; TPU v5e-8**. No other GPU choice was exposed in that account's menu. Session remained “off (run a cell to start).” No choice was selected and no cell/version was run. |
| Required BF16 execution | **BLOCKED.** T4 is Turing; it lacks native BF16. The standard vLLM CUDA path excludes BF16 for Turing and requires compute capability ≥8.0. No suitable BF16 GPU was exposed. This is a hardware/backend compatibility finding, not a model-load failure. |
| Actual device/free memory, R, isolation, logging and cancellation | **Not runtime-verified.** Stopped at the hardware/precision gate; these must still pass on any suitable existing environment. |

The GPU option is a fresh UI observation, not an inference from EXP-020C's historical runtime label. Only an existing notebook's settings menu was inspected, without changing its code, accelerator, saved version or results. The temporary browser tab was closed. The UI observation establishes account-selectable options, not a physical device allocation or future availability guarantee.

The hardware interpretation follows [NVIDIA's T4 specification](https://www.nvidia.com/en-us/data-center/tesla-t4/), [Ampere BF16 documentation](https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html), and the [vLLM CUDA dtype checks](https://github.com/vllm-project/vllm/blob/main/vllm/platforms/cuda.py). These are source/specification checks, not a claim that a particular vLLM version was installed or benchmarked on Kaggle. Software BF16 representation/emulation is not evidence of a supported native BF16 serving path. No emulation, FP16 substitution, quantization, TPU migration, tensor-parallel adaptation or GPU expansion was attempted.

The authors' [pinned evaluation implementation](https://github.com/jmu27/FisherR1/blob/968dd38bea50102a313d7d36843aba564eabc33f/evaluation/run_benchmark.py) was consulted: it uses an API endpoint and persistent R subprocess. No runner adaptation or new inference infrastructure was developed. Its subprocess alone does not enforce answer isolation. Because the precision gate blocked launch, no R/runtime or isolation test is represented as passed, and no smoke problems were prepared or submitted. No scored task was sent to a model or remote runner.

## Resource evidence and estimate

Both pinned weight indexes report **15,231,233,024 bytes per model** (14.19 GiB). This is file-index metadata, not measured peak VRAM. At unchanged BF16, the config-derived KV-cache arithmetic is `28 × 2 × 4 × 128 × 2 = 57,344 bytes/token`; a 24,576-token sequence needs about 1.31 GiB of KV storage, before serving workspace, activations and allocator overhead. Weight bytes plus that KV estimate are about 15.50 GiB. These planning quantities do not establish fit on a nominal 16 GB T4; actual device/free memory was not measured. Two cards do not automatically form a single memory pool. Precision is the first blocker irrespective of a future memory calculation.

| Current stage consumption | Total |
|---|---:|
| Job submissions / GPU allocations | 0 / 0 |
| Weight downloads / model loads | 0 / 0 |
| Unscored / scored trajectories | 0 / 0 |
| Generated tokens | 0 |
| Allocated GPU time | 0 seconds |
| Inference-session wall time | 0 seconds; session never started |
| Paid allocation/spend | $0 |

Small public config/tokenizer-config/generation-config/index files were downloaded; checkpoint tensors and full tokenizer vocabulary files were not. Local/browser preflight activity is not GPU allocation or inference-session time. Prior unrelated experiments are excluded from these totals.

**Measured full-192 resource projection: unavailable.** No model load, prefill/decode, R round-trip or parsing performance was measured, so applying 25% headroom to a throughput guess would be misleading. The remaining ceilings are 12 allocated GPU-hours and 16 inference-session wall hours, with the $50 nominal ceiling unchanged but **$0 paid allocation authorized**. No smoke tokens or trajectories have been consumed; the cap remains four per model/eight total (at most 65,536 generated tokens).

On a suitable existing environment, retain sequential BF16 models on the same device/backend, temperature 0.3, top-p 0.9, 10 turns, 2,048 new tokens/turn, 8,192 generated tokens/trajectory, 24,576 context, 30-second R calls and 12-minute trajectory wall cap. Before a smoke launch, verify actual GPU fit/native BF16, R compatibility, enforced exclusion of all keys/reference sources/docs/tests, logging/accounting and cancellation. Use separate unscored development problems. Then project the **192 additional** trajectories using model-specific measured load/prefill/decode/tool/idle components plus 25% headroom against the allocation remaining after smoke; count all allocated devices. Preserve all other frozen stopping conditions and do not silently relax precision or caps.

## Disposition and preservation

**REVISE operational readiness; no GO for full-bank inference or smoke on the currently exposed Kaggle GPU configuration.** The genuine technical blocker is a missing suitable BF16 GPU execution path. No broad claim is made that every free provider or every possible backend is infeasible. Resumption requires evidence of a suitable existing free environment under the unchanged protocol; this stage stops without building one. Human statistical review is a separate prerequisite for future scored inference, not the reason this smoke attempt stopped.

Base: merged main `bdb2eb6` (PR #38). Applicable instructions were searched in the checkout and parent directories; no `AGENTS.md` was found. Read the merged [research audit](fisher_r1_research_audit.md), [pilot protocol](fisher_r1_pilot_protocol.md), [preparation report](fisher_r1_dataset_preparation.md), [statistical review](fisher_r1_statistical_review.md), [v2 addendum](fisher_r1_evaluation_contract_v2.md) and [scoring contract](../experiments/fisher_r1_contract_v2/contract.json). All existing experiments and conclusions are preserved.

The [original bank freeze](../experiments/fisher_r1/bank_v1/freeze.json) SHA-256 remains `9f54bf7e8bf3fa8c0819dab279652df92dc761284092fcfcb8966e01b3d4eb76`; [v2 freeze](../experiments/fisher_r1_contract_v2/freeze.json) remains `11b9a3a6778167a7d1617fa2862967a26325d3c97ccd537cbc0e402ec9f7676c`. Their pending human-review flags remain untouched. No model-derived benchmark evidence, scoring changes, training or dataset edits occurred.

Validation: existing integrity verifier before/after, JSON parsing, authorization/evidence consistency, local links, parent digests and git scope/whitespace checks. This change adds no executable scoring/inference behavior; no comprehensive numerical audit or model tests were run.
