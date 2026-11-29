# Proposed inference-only pilot: Fisher-R1 statistical transfer

Date: 2026-11-29. State: **protocol accepted for CPU dataset preparation; no model inference executed**. CPU-stage findings and review gates: [dataset preparation](fisher_r1_dataset_preparation.md). Companion: [research audit](fisher_r1_research_audit.md).

## Question, estimands and limits

Does Fisher-R1-7B outperform its exact Qwen backbone on independently generated statistical problems, and does its advantage survive changes to design and inferential target after controlling for surface wording and execution budget?

Compare the final **SFT+RL** checkpoint with its instruction-tuned backbone. This measures the combined post-training association with performance under fixed evaluation conditions. It cannot isolate RL’s causal contribution, demonstrate novel internal reasoning, eliminate pretraining contamination, or establish that a method was absent from training. The authors already report synthetic-to-real transfer and additional supplementary extensions; novelty must center on matched inferential changes and validity auditing.

Primary outcome: unconditional **valid executed inference success** on the shifted problems. A success requires the intended estimand/null, a prespecified admissible analysis, successful execution on the permitted data, a faithfully reported numerical result, and a decision consistent with that result and alpha. Surface labels or a matching p-value alone do not pass.

Primary contrast: Fisher minus Qwen success rate, averaging B and C within each underlying instance, then equally over 32 instances. Secondary contrasts: the original shifted-B minus familiar-A difference in model advantage, plus attenuation defined as familiar-A advantage minus the average shifted-B/C advantage. Both are paired within underlying instance and receive cluster intervals. Wording sensitivity is C minus B. Positive results are evidence of transfer on these constructions; negative results bound this pilot, not all statistical reasoning.

## Models and provenance

| Role | Model | Proposed pinned revision |
|---|---|---|
| Post-trained | `May2222/Fisher-R1-7B` | `9da72c15ac1420737e6d1283d99a3b76138f7dc5` |
| Backbone | `Qwen/Qwen2.5-Coder-7B-Instruct` | `c03e6d358207e414f1eca0bb1891e29f1db0e242` |

These revisions were returned by public metadata on the audit date. The model card confirms backbone identity; the historical initialization commit is not disclosed. Before execution, inspect only small tokenizer/config/index files, check architecture and tokenizer compatibility, and record the remaining provenance uncertainty. If evidence points to a different backbone, stop and revise the protocol before any evaluation. Do not substitute Qwen base, Math, another size, or a quantized checkpoint silently.

Use both models sequentially in BF16 on the same device/backend. Use each released tokenizer and the same message contents and tool schema; record the rendered prompt and tokenizer hashes. Model-native chat-template differences are part of the released interfaces and should be reported. No quantization, adapters, retrieval augmentation, additional fine-tuning, model selection, best-of-N, or answer feedback is proposed.

## Minimal problem bank: 96 scored tasks, 192 trajectories

Construct four inferential motifs, eight independently seeded instances per motif. Each instance has three variants (A/B/C), giving 32 instance clusters and 96 tasks. All problems are independently written and generated for this study; do not reuse Fisher templates, teacher traces, P-Bench tables, answer keys or question phrasing. The audit’s examples inform the conceptual comparison, not the data or prose. Keep tasks within training-range sizes; large-n transfer is already an author-reported direction.

| Motif | A: familiar analysis | B: controlled inferential change | C: surface control |
|---|---|---|---|
| Continuous outcomes | Independent groups; difference of means; unequal-variance inference | Matched/repeated measurements; mean within-pair difference; pairing must enter analysis | Rephrase B and rename/reorder columns; same numbers, design and hypothesis |
| Binary outcomes | Independent groups; equality of event probabilities, small counts | Matched binary outcomes; equality of discordant transition probabilities | Same B inference with different domain narrative and neutral variable names |
| Adjustment | Randomized exposure; marginal mean contrast in a linear outcome model | Observational exposure with explicit measured-confounder structure; specified conditional exposure coefficient | Rephrase B without naming regression or its implementation |
| Association | Continuous measurements; linear association target in a Gaussian model | Ordinal measurements; monotone rank-association null, with ties handled explicitly | Same B values and rank target with changed narrative and column order |

Each B problem states enough design information to identify the intended target without prescribing a named statistical test. Do not expect a model to infer pairing, randomization, confounding or an estimand from numeric distributions alone. A and B share a narrative skeleton and marginal scales where feasible; B may require different tables/DGPs. Thus the A→B contrast measures a specified **bundle** of design and data changes, not a perfectly isolated one-feature intervention. Record every changed factor. B→C keeps the table identical up to a reversible permutation/renaming, isolating wording/schema sensitivity.

Intended reference analyses: A/B continuous Welch/paired t; binary two-sided Fisher exact/exact McNemar; adjustment unadjusted/adjusted linear coefficient t-tests; association Pearson/Spearman with a fixed ties/asymptotic convention. These are anchors, not an exclusive string-match list. Methods such as McNemar are **not certified unseen** without the missing training inventory. The analyst must prespecify equivalent acceptable analyses for each target, including variance, df, sidedness and numerical conventions. An alternative procedure can be valid yet produce a different p-value; score it against its own frozen implementation rather than forcing agreement with the anchor.

### CPU generation and reference validation (authorized stage; human review pending)

1. Use deterministic local simulation, not a teacher LLM, for data and numerical keys. Record RNG implementation/version, master seed `260807437`, motif/instance sub-seeds, generation parameters and hashes. Proposed nominal sizes: 80 independent observations per group / 80 pairs for continuous tasks; 80 per group / 80 pairs for binary; 240 rows for adjustment; 160 rows for association. Keep inputs as CSVs loaded into R, not raw tables pasted into the model context.
2. Allocate four null and four nonzero-effect instances per motif. Specify parameters before generation. Do not keep drawing until p falls on a preferred side of 0.05. Realized decisions may be imbalanced; report counts. Generative null/effect labels are not answer decisions. Ordinal transformations and ties are part of the frozen DGP; define the rank null precisely. Explicitly state complete-data handling; missingness, optional stopping, multiplicity and large-n tasks are outside this minimal bank.
3. Specify each question, target, hypothesis, allowable conditioning variables, sample inclusion and admissible procedures. For the observational motif, disclose sufficient assumptions for the requested conditional association; do not score a causal claim from regression alone.
4. Compute keys using canonical R and an independent formula or second implementation on CPU. Require p-value agreement `abs(diff) <= 1e-8 + 1e-6*abs(reference)` for the **same** procedure; adjudicate discrete-test, tie and df conventions before freeze. For asymptotic reference procedures, prespecify 10,000 null simulations per design and require the upper endpoint of a 95% binomial interval for realized type-I error at alpha 0.05 to be at most 0.06. Failure requires a documented reference/design amendment before inference; do not remove individual scored null realizations. Exact procedures can instead be checked against their mathematical finite-sample guarantee. Freeze acceptable numerical tolerances and alternative procedures before seeing model outputs.
5. A statistician reviews all 32 designs and their variants. Check that model-visible files reveal neither method labels nor answers. Keep answer keys and reference code outside the agent’s readable filesystem. Store a frozen manifest including every task and reference hash, primary/secondary outcomes, exclusion rules, software versions and budgets. No pilot-derived prompt tuning.

Generation/QC failures are repaired before inference, with a public change log. If the admissible-analysis set cannot be settled for a motif, stop and amend the bank before execution; do not swap difficult tasks after seeing responses. Use separate development/smoke examples that never enter the 96 scored tasks.

## Matched inference protocol

Use an existing local or approved hosted inference backend supporting the models and a persistent R tool, with identical package versions and privileges. Proposed packages are base R, `stats`, and any explicitly frozen additional packages needed by an admissible alternative. No infrastructure is built in this stage. If a suitable execution environment is unavailable, stop rather than start an infrastructure project.

Both models receive the same statistical-agent system instructions, preloaded `data`, scientific question and output schema. Preserve Fisher’s think/code/observation/answer interaction style to avoid handicapping its trained interface. Prompt for an explicit method/rationale, target, test statistic, exact numeric p-value and alpha-0.05 decision. Do not reveal reference answers, reward, or whether a variant is shifted. Keep tool outputs truthful and model-generated code read-only with respect to inputs; the execution environment must prevent access to answer keys or unrelated repository files.

Proposed caps per trajectory: **10 assistant turns, 2,048 generated tokens per turn, 8,192 generated tokens total, 24,576 tokens total context, 30 seconds per R call, 12 minutes total wall time**. No silent left-truncation of task information/history; context exhaustion is a recorded failure. These smaller caps differ from the paper’s 20×4,096 budget. Temperature 0.3, top-p 0.9, one sample per task; use fixed recorded sampling seeds and deterministic task ordering, balanced across variants. No cross-task conversational history. A seed is a reproducibility aid, not a guarantee of bit-identical output across hardware.

Alternate the order of the two model blocks by a frozen coin flip; use the same task order for both. Run sequentially to avoid simultaneous weight residency. Any model-specific prompt/template adaptation must be documented and frozen using unscored examples, then applied according to the same rule to both models. Log full trajectories, executed code/stdout/stderr, stop reason, generated and prefill tokens, wall time, device, precision and backend versions.

## Scoring and analysis

An analyst blinded to model and variant labels audits the execution trace against the task’s frozen admissible analyses. Recompute the chosen admissible procedure from the actual input and check the reported value against that procedure (`abs(diff) <= 1e-6 + 1e-3*abs(reference)`); use frozen method-specific exceptions only when reference validation requires them. Verify the decision from the computed result. Code that computes one analysis but reports another fails faithful reporting. Review every disputed case and a fixed 25% sample of undisputed judgments with a second reviewer. New valid alternatives discovered after freeze require transparent adjudication and a sensitivity analysis; retain the original frozen score.

Report these separate outcomes with denominators for each model/variant/motif:

- Primary valid executed inference success, counting all tasks including operational failures.
- Paper-compatible Raw and Strict (`|delta z| < 0.5`) against the anchor, using its released p floor/cap conventions; report disagreement with validity scoring. Also show numerical error and tiny-p saturation separately.
- Parse/format success, completed execution, method/estimand validity, faithful reporting and decision consistency. Conditional-on-completion results are descriptive because completion selects different tasks across models.
- Pair-level B/C stability and whether method choices adapt from A to B. A textual rationale alone does not verify internal reasoning.

Use paired differences and 10,000 stratified cluster-bootstrap resamples (seed `260807438`), resampling the eight underlying instances within each motif and keeping A/B/C and both models together. Average motifs equally. Report 95% intervals and all four motif effects; do not treat 192 trajectories or B/C paraphrases as independent observations. The fixed four motifs do not support inference to all statistical methods. Secondary endpoints are descriptive, without selectively highlighting nominal p-values.

With only 32 instance clusters, uncertainty is substantial: a bounded paired difference has a conservative normal-approximation 95% half-width up to about 35 percentage points (`1.96/sqrt(32)`). Actual width depends on paired outcomes and clustering; this is a planning bound, not a power guarantee. The pilot can identify gross brittleness and operational failures, not certify a small improvement or prove equivalence.

## Compute and labor estimate

Estimates below are arithmetic planning assumptions, **not measured throughput or provider quotations**. No GPU price lookup or reservation is required for this proposal.

| Resource | Proposed requirement / calculation |
|---|---|
| Weight memory | 7.616B × 2 bytes = 15.23 GB = 14.19 GiB per model; load sequentially |
| KV cache | From released config: 28 layers × 2(K,V) × 4 KV heads × 128 head dimension × 2 bytes = 57,344 bytes/token/sequence; 24,576 tokens ≈1.31 GiB per sequence |
| GPU | Prefer one existing 40–48 GB GPU; 24 GB may fit with concurrency 1 and restricted cache but is not guaranteed. No multi-GPU requirement. Budget activations, serving workspace and allocator overhead beyond weights/KV. |
| Host | 32–64 GB RAM, roughly 40–60 GB free disk for both ~15.23 GB checkpoints, tokenizer/runtime cache and logs; no duplicate weight snapshots |
| Expected generation | 192 × 2,000–4,000 = 384,000–768,000 output tokens |
| Absolute token cap | 192 × 8,192 = 1,572,864 generated tokens; per-turn cap does not override the trajectory cap; eight unscored smoke trajectories add at most 65,536 tokens (1,638,400 including smoke) |
| Illustrative decode time | At aggregate 20–60 output tokens/s: expected 1.8–10.7 hours; worst token cap 7.3–21.8 hours, before prefill/tool/startup overhead |
| Planning envelope | Roughly 4–14 elapsed GPU-hours allowing overhead, with a **hard 12 allocated GPU-hour cap**: completion is not guaranteed at the slow end |
| Prefill cost | Long multi-turn histories can dominate; with at most ten calls and 24,576 context tokens, a crude ceiling is 47.2M input tokens across 192 trajectories. Measure actual cache reuse/prefill time on smoke tasks before committing to the bank. |
| CPU reference work | Small tables and standard tests: plan 1–2 CPU-hours for generation, dual implementations and calibration checks; package/environment availability unverified |
| Human effort | Approximately 1–2 days for independent questions/reference review plus 8–16 hours of blinded trace audit/adjudication; statistical judgment is a larger cost than generating keys |

The proposed operational ceiling is **12 allocated GPU-hours, 16 wall-clock hours for the inference session, and $50 in paid compute, whichever is reached first**. The dollar amount is a spending cap, not an estimate of a particular GPU’s rate. Include model load/idle time in allocated GPU-hours. At launch, obtain the actual rate and reduce the feasible time to `min(12, 50/hourly_rate)` hours. Weight downloads (~30.5 GB total) and environment setup occur only after separate approval; neither has occurred here.

## Gates and stopping criteria

**Stage authorization:** the original audit stopped after documents and a review PR. The subsequent user authorization permits CPU dataset construction and reference validation only; stop after that stage and its review PR. No model download, inference, GPU execution or training follows automatically. See the preparation report for the frozen candidate and pending human review.

**Before a future pilot:** require explicit execution approval, frozen tasks/references, an agreed budget, verified backbone identity/provenance limits, and an existing environment with usable R and inference support. Failure to verify any requirement means no inference launch. The missing 27-method inventory prohibits unseen-method claims but does not prohibit an explicitly qualified independent-task comparison.

**Future smoke gate:** at most four separate unscored tasks per model (eight trajectories total), included in the same compute/dollar cap. Smoke must establish model loading, tool round-trips, logs, answer parsing and cancellation access. Project the full bank using observed output/prefill/tool time with 25% headroom. If projection exceeds remaining allocation or the prompt cannot run unchanged for both models, stop and propose an amendment; do not tune on scored tasks. Stop on OOM rather than silently quantize or change one model’s context.

**During evaluation:** stop immediately for answer-key exposure, incorrect reference semantics, backbone mismatch, loss of cost/cancellation visibility, or repeated service failure (three consecutive infrastructure failures). Never expand GPU count, budget, token caps or sample count. Model syntax errors, turn/token exhaustion and wrong answers are outcomes, not reasons to rerun. Permit at most one retry for a documented infrastructure failure, with the original retained and retry tokens/time charged. At a budget stop, preserve all outputs and report missingness; no significance-based early stopping or optional extension. Unattempted tasks and exhausted infrastructure retries are missing, not model errors. If either model lacks a scored response, mark the preregistered full-bank primary result incomplete; any complete-pair estimate is descriptive and accompanied by the missingness pattern. Do not infer a model advantage from unmatched partial model blocks.

**After the frozen bank:** stop inference. Report the prespecified contrasts and uncertainty. A follow-up is worth review if the shifted-task advantage is at least 10 percentage points with a cluster interval above zero and gains appear in at least three motifs; this is a practical screening rule, not a publication claim. Assess attenuation with the paired interaction: (Fisher_A−Qwen_A)−[(Fisher_B−Qwen_B)+(Fisher_C−Qwen_C)]/2. Evidence of attenuation of a positive familiar advantage requires a 95% interval above zero for this interaction and evidence of a positive familiar advantage. Attenuation can coexist with positive shifted gains. An uncertain interaction, or an uncertain/nonpositive shifted point estimate alone, is inconclusive about specialization. A negative shifted interval supports a deficit on the tested tasks, not a universal specialization claim. A negative interval supports a deficit on these tasks; an interval spanning zero does not establish no transfer. If >20% of trajectories in either model fail for operational/budget reasons, prioritize feasibility and label inferential interpretation limited. Do not auto-expand the sample or initiate training under any outcome.
