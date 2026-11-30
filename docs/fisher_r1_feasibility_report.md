# Fisher-R1 inference feasibility: authorization and first-gate stop

2026-11-29 (America/Los_Angeles). **REVISE — human statistical review completion is not attested.** No technical feasibility conclusion is possible yet. No Kaggle job, GPU allocation, model download, model load or inference trajectory was initiated. This is an AI-assisted authorization record, not human statistical review or independent expert approval.

The investigator authorized a conditional feasibility stage and instructed a stop at the first unresolved material blocker. Their approval of the designs and contract is expressly “subject to completing human statistical review.” The conversation does not attest completion. The [historical review register](../experiments/fisher_r1/bank_v1/private/human_review.csv) has 32 pending design records and blank reviewers. This establishes a missing attestation, not that review could not have occurred offline. Step 1 therefore stops execution before technical preflight or smoke testing.

## Actual authorization and minimum amendment

The [versioned authorization record](../experiments/fisher_r1_feasibility/authorization.json), `feasibility-authorization-1.0.0`, records the investigator's decisions from this conversation:

- The frozen designs and evaluation contract v2.0.0 are accepted for an exploratory pilot, conditional on completing human statistical review.
- Investigator signoff may replace independent expert approval for this exploratory stage, with this documented amendment and adjudication arrangement.
- The disclosed uncertainty about the historical Qwen initialization revision is accepted. This does not waive verification of the actual checkpoint identities/revisions.
- At most eight unscored trajectories are authorized: four separate development problems per model, preferably one per motif. None may use the 96 scored tasks.
- Kaggle GPU use is authorized if technically suitable. The existing resource ceilings and stopping conditions apply; paid allocation requires separate approval and is not authorized now.

**Scoped review-authority amendment:** for this exploratory feasibility stage, the investigator may perform the human statistical review and provide final signoff instead of requiring a separate independent or credentialed expert. Completion of human statistical review remains required. Neither credentials nor completed review are inferred from the authorization. This is an external authorization/governance addendum, not evaluation contract v3: it changes no statistical eligibility criterion, numerical tolerance, metric, task, reference answer or inference setting. It does not authorize execution of the scored bank.

**Adjudication arrangement:** the investigator is the human reviewer and final signoff authority; an explicitly identified AI assistant may supply a separate technical assessment. The AI assessment is not a second human review or independent expert approval. Preserve v2's two-reviewer, model-blinded assessment, evidence records and symmetric rulings across both models; retain the protocol's review of every disputed case and fixed 25% sample of undisputed judgments. Record actual reviewer identities/types when work occurs, not invented names now. Unlisted methods remain pending until scientific validity, compliance and independent numerical verification are resolved under v2. Disagreement or unavailable verification stays pending; do not force canonical p-value agreement or silently discard tasks. No adjudication or review is recorded as completed by this amendment.

The frozen contract's historical pending/unauthorized flags remain intact. This addendum records subsequent **conditional** smoke authorization without treating those historical flags as a veto on the investigator's new instructions or marking the current review condition complete.

**Only remaining approval gate before technical preflight:** obtain a dated investigator attestation identifying the actual human reviewer/role, coverage of all 32 designs and 96 variants and v2 contract, and disposition of material scientific issues, confirming completion and investigator signoff under this amendment. A separate attestation referencing the freezes below is sufficient; do not overwrite the frozen pending register. The accepted provenance limitation, conditional Kaggle use, eight-trajectory cap and existing ceilings need no repeat authorization. Technical gates still must pass afterward. Any paid allocation remains unauthorized; a free suitable environment is required under current authority.

## Frozen scope and documents consulted

Base: merged main `c14c42cff439714c4e94542823bf0996865bf343` (PR #37). Consulted the [research audit](fisher_r1_research_audit.md), [pilot protocol](fisher_r1_pilot_protocol.md), [preparation report](fisher_r1_dataset_preparation.md), [AI statistical review](fisher_r1_statistical_review.md), [v2 addendum](fisher_r1_evaluation_contract_v2.md), [v2 scoring contract](../experiments/fisher_r1_contract_v2/contract.json), freeze manifests and historical review register. No applicable `AGENTS.md` was found in the checkout or applicable parent directories. Existing experiments and conclusions are preserved.

| Authorization target | SHA-256 of freeze manifest |
|---|---|
| [Original bank freeze](../experiments/fisher_r1/bank_v1/freeze.json) | `9f54bf7e8bf3fa8c0819dab279652df92dc761284092fcfcb8966e01b3d4eb76` |
| [Evaluation contract v2 freeze](../experiments/fisher_r1_contract_v2/freeze.json) | `11b9a3a6778167a7d1617fa2862967a26325d3c97ccd537cbc0e402ec9f7676c` |

These two manifest digests were read to identify the authorization targets. This is **not** a fresh full inventory integrity verification or numerical audit. No frozen file was modified. The v2 primary remains validity AND execution AND numerical accuracy AND conclusion correctness AND terminal format; requested-procedure compliance is a separate axis and stricter secondary success. Canonical Raw/Strict remain unchanged. A/B difficulty/power differences and exploratory attenuation uncertainty remain interpretation limits: an uncertain interaction or a nonpositive shifted point estimate alone cannot establish specialization.

## Technical preflight disposition

All technical gates below are **deferred, not passed or failed**. The first approval blocker precedes them. No small upstream config/tokenizer downloads or live Kaggle account/runtime checks were made in this stage.

| Gate | Recorded context and required evidence on resumption |
|---|---|
| Complete bank/contract integrity | Verify the original inventories/source hashes and child freeze before launch; identifying the two manifest digests alone is insufficient. |
| Pinned revisions | Protocol declares Fisher `May2222/Fisher-R1-7B@9da72c15ac1420737e6d1283d99a3b76138f7dc5` and Qwen `Qwen/Qwen2.5-Coder-7B-Instruct@c03e6d358207e414f1eca0bb1891e29f1db0e242`. Not reverified upstream here. |
| Architecture/tokenizers | Inspect small pinned config, index and tokenizer files, record hashes/templates, confirm the same task/tool messages and compatible backend. No checkpoint substitution. |
| Kaggle GPU and precision | Verify actual available device/count, free memory, native BF16 capability, free quota and suitable unchanged context. No live availability evidence exists here. Historical hardware from other experiments is not evidence of current suitability. No silent FP16, quantization or GPU expansion. |
| R and authors' implementation | Prefer the audited authors' `evaluation/run_benchmark.py` at commit `968dd38bea50102a313d7d36843aba564eabc33f`. Verify compatible persistent R/tool behavior, package versions and caps; no runner adaptation was made here. CPU reference WebR evidence does not establish a model-execution environment. |
| Answer isolation | Demonstrate enforced exclusion of keys, source, tests, docs and private metadata from model/R access. A separate folder or persistent R subprocess alone is not a security boundary. Smoke must use only separate unscored development problems. |
| Logging/accounting/cancellation | Demonstrate full token/prefill/tool/parser/load-time records, GPU allocation/idle-time and cost accounting, explicit hard stops and usable cancellation. No live cancellation test was attempted. |

A suitable existing environment is required; if unavailable, stop rather than develop infrastructure. This report does not claim a hardware failure or an incompatibility.

## Consumption, resource estimate and disposition

| This feasibility attempt | Observed total |
|---|---:|
| Job submissions / GPU allocations | 0 / 0 |
| Weight downloads / model loads | 0 / 0 |
| Unscored / scored trajectories | 0 / 0 |
| Generated tokens | 0 |
| Allocated GPU time | 0 seconds |
| Inference-session wall time | 0 seconds; session not started |
| Paid compute | $0 |

These are this attempt's totals, not unrelated repository experiment accounting. There are no smoke outputs, parse results, R tool results, measured GPU-memory figures or measured throughput. The full 192-trajectory resource estimate is **not estimable from measured evidence**. The protocol's illustrative throughput assumptions are not measurements and are not used to recommend GO.

The ceilings remain **12 allocated GPU-hours, 16 inference-session wall-clock hours, and a $50 nominal cost ceiling**, including smoke, loading and idle time. Current authorized paid spend is **$0**. No more than eight smoke trajectories (four per model) may run; total smoke output cap remains 65,536 tokens. None have been consumed here. Retain BF16, the same device/backend for sequential models, temperature 0.3, top-p 0.9, 10 turns, 2,048 new tokens/turn, 8,192 generated tokens/trajectory, 24,576 context, 30-second R calls and 12-minute trajectory wall cap.

After the attestation and all technical gates pass, a future smoke can measure each model's loading, prefill, generation, tools, parsing and actual allocated-device time. Project the **192 additional scored trajectories** from model-specific observed per-trajectory components, include future loading/idle overhead, add the prescribed 25% headroom, and compare against ceilings remaining after smoke; GPU-hours count every allocated device. Report uncertainty from only four development problems per model, not a guaranteed completion estimate. Stop on an over-budget projection, OOM, reference exposure, incompatible interface, loss of accounting/cancellation or other frozen stopping conditions; do not silently adapt precision, retry beyond the eight-total authorization, or expand resources. A favorable smoke recommendation would still not authorize the scored-bank run in this stage.

**Disposition: REVISE readiness, retain the frozen bank and v2 contract.** The first unresolved material blocker is the unfulfilled human-review completion attestation, not a demonstrated scientific or technical defect. Stop here. No comprehensive numerical audit, new smoke bank, inference infrastructure or model execution was undertaken.

Validation for this documentation change: parsed the authorization JSON, checked its two parent-manifest digests and links, and confirmed the git change set contains only this report and the authorization sidecar. No new executable behavior was introduced; no numerical or inference tests were run.
