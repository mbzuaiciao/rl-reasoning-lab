# Fisher-R1 scored exploratory experiment: inference complete, adjudication pending

Investigator attestation date: **November 29, 2026, America/Los_Angeles**. Run: November 29, 18:36–21:48 PST (November 30, 02:36–05:48 UTC). All **192/192 authorized trajectories** were attempted once. No additional smoke, retries, training, quantization, paid allocation or resource expansion occurred. **The primary scientific result is pending response adjudication.** This report contains canonical comparison diagnostics and an **AI-assisted, unblinded technical screen**, not completed blinded statistical scoring or independent expert approval.

## Authorization and preserved contract

The investigator explicitly attested completion of human statistical review of all 32 designs, 96 variants and evaluation contract v2.0.0; accepted the disclosed scientific limitations, historical Qwen initialization uncertainty, measured projection and budget-exhaustion risk; and authorized all 192 scored trajectories. [Dated attestation](https://github.com/mbzuaiciao/rl-reasoning-lab/blob/main/experiments/fisher_r1_scored/attestation.json) records the actual conversation decisions under the previously agreed investigator-signoff amendment. It does not invent a reviewer name, independent expert review, or approval of the subsequently generated responses. **Human response scoring, disputes and required second review remain pending.**

Read with the [approved pilot protocol](https://github.com/mbzuaiciao/rl-reasoning-lab/blob/main/docs/fisher_r1_pilot_protocol.md), [statistical review](https://github.com/mbzuaiciao/rl-reasoning-lab/blob/main/docs/fisher_r1_statistical_review.md), [v2 evaluation contract](https://github.com/mbzuaiciao/rl-reasoning-lab/blob/main/docs/fisher_r1_evaluation_contract_v2.md), [PR #40 operational report](https://github.com/mbzuaiciao/rl-reasoning-lab/blob/main/docs/fisher_r1_fp16_operational_report.md), [complete frozen bank](https://github.com/mbzuaiciao/rl-reasoning-lab/tree/main/experiments/fisher_r1/bank_v1) and [machine-readable scoring contract](https://github.com/mbzuaiciao/rl-reasoning-lab/blob/main/experiments/fisher_r1_contract_v2/contract.json). Historical “pending/unauthorized” fields in frozen files describe their original stage; the dated authorization sidecar supplies the subsequent investigator decision. Those frozen bytes were not edited.

The original bank freeze remains `9f54bf7e8bf3fa8c0819dab279652df92dc761284092fcfcb8966e01b3d4eb76`; the v2 freeze remains `11b9a3a6778167a7d1617fa2862967a26325d3c97ccd537cbc0e402ec9f7676c`. Integrity verification passed before launch and during offline analysis. No question, dataset, canonical reference, scoring criterion or earlier conclusion changed. No applicable `AGENTS.md` was found in this checkout or its applicable parents.

## Execution and resource evidence

The single private [Kaggle run](https://www.kaggle.com/code/chingchao/fisher-r1-scored-comparison), version 1, session `375995027`, reused PR #40's staged checkpoints, offline wheels, exact helper/prompt/parser and Docker image. Each staged file was checked against the pinned receipts before loading. No weights were downloaded again. Checkpoints:

- `May2222/Fisher-R1-7B@9da72c15ac1420737e6d1283d99a3b76138f7dc5`
- `Qwen/Qwen2.5-Coder-7B-Instruct@c03e6d358207e414f1eca0bb1891e29f1db0e242`

Both ran sequentially, Qwen then Fisher, in **FP16 with FP16 KV**, vLLM **0.26.0**, Ray **2.60.0**, PP=2/TP=1 on the same T4 x2 allocation. Torch 2.11.0+cu130, Transformers 5.20.2, Triton 3.6.0 and OpenAI client 2.54.0 matched the smoke environment. Actual Docker digest and attachments are in [runtime metadata](https://github.com/mbzuaiciao/rl-reasoning-lab/blob/main/experiments/fisher_r1_scored/run/runtime-metadata.json). Standard TRITON_ATTN, eager execution, 0.85 memory utilization, concurrency 1 and chunked prefill settings were unchanged.

Context 24,576; ten turns; 2,048 output tokens/turn; 8,192 output tokens/trajectory; temperature 0.3; top-p 0.9; 30 seconds/R call; 720 seconds/trajectory. The [pre-output run freeze](https://github.com/mbzuaiciao/rl-reasoning-lab/blob/main/experiments/fisher_r1_scored/run-freeze.json) pins submitted source, authorization and [ordering/seeds/budget plan](https://github.com/mbzuaiciao/rl-reasoning-lab/blob/main/experiments/fisher_r1_scored/plan.json). Eight deterministic 12-task blocks each cover every motif and A/B/C, with the same order and task/turn seeds for both models. No scored-output inspection changed any settings.

Only the exact 192 public question/CSV files and the unchanged PR #40 helper were attached alongside checkpoints/dependencies. References, generator, scoring metadata, variant mapping, prior trajectories and repository checkout were absent. R ran as UID 65534 with sanitized environment, read-only input access and a fresh process per task. The probe returned `UID 65534 WRITE -1` and `R_TOOL_OK 10 PRIVATE -1`; saved outputs/server logs lived in a root-only 0700 directory, inaccessible to R. Internet was disabled. The runtime itself retained task inputs, not answer keys. All public-bank inputs were readable in the attached input artifact; this was answer isolation, not a per-task filesystem jail. No trace requested another task’s files. Qwen `t0040` attempted package downloads/installations, which failed on destination/library permissions; Internet was disabled and no additional package was installed. Full raw prompts and outputs remain in the private Kaggle artifact and original local download.

| Operational measure | Qwen | Fisher |
|---|---:|---:|
| Attempted / planned | 96/96 | 96/96 |
| Terminal reports | 95/96 | 96/96 |
| Parseable p + conclusion | 82/96 | 96/96 |
| Turn-cap failures | 1/96 | 0/96 |
| Infrastructure failures / retries | 0 / 0 | 0 / 0 |
| Generated tokens | 57,384 | 122,354 |
| Prefill tokens (sum across turns) | 287,956 | 701,165 |
| Loading seconds | 152.13 | 160.11 |
| Trajectory seconds, summed | 3,468.78 | 7,407.88 |
| Generated tokens / API second | 16.83 | 16.69 |
| R calls: successful / total | 125/152 | 338/381 |
| Trajectories with at least one R error | 13/96 | 33/96 |

R errors can be recovered within a trajectory and are not automatically whole-trajectory failures. Qwen's sole turn-cap case was `t0040`. Parser/format failure is also distinct from operational failure. The original parser was retained, including its sensitivity to mathematical formatting; canonical differences therefore include interface/reporting effects. No retrospective parser repair was applied.

Peak sampled memory was **13,079 MiB on GPU 0 and 13,129 MiB on GPU 1**, below each card's 15,360 MiB NVML total. No OOM, backend failure or diagnosed FP16 nonfinite generation was observed; this does not certify every internal logit or BF16/FP16 equivalence. PR #40's complete checkpoint conversion-finiteness checks and disclosed FP16 underflow remain applicable. Eight Fisher R calls emitted `Inf`/`NaN` text: mostly infinite odds-ratio estimates/interval endpoints, with one degenerate chi-square call emitting NaN (`t0049`, turn 5). These are statistical/tool outputs, not evidence of a nonfinite neural-network conversion. Their scientific interpretation belongs in response review.

The runner finished in **11,549.84 seconds (3.2083 hours)**. Provider quota increased by 11,557.961 seconds; counted across both cards this is **6.4211 device-GPU-hours** for the scored session. For ceiling enforcement we use the more conservative submission-to-terminal-observation bound: **6.5536 additional**, **7.3451 total including the prior 0.7915**, leaving **4.6549 of the 12 device-GPU-hours unspent**. Overall charged wall time, including prior active work and this stage's CPU staging interval, is **3.9694 hours**, below 16. The additional run stayed below the approved 7.1928-device-hour projection with 25% headroom. Remaining allocation is accounting only, not authorization to run more tasks.

Paid cost **$0**; paid scaling false; terminal reserved quota zero. The runner checked a time-only workload forecast before each trajectory and stopped on configured material failures. Kaggle timeout was 19,200 seconds, with an external 19,800-second cancellation deadline and shutdown reserve. The external monitor queried status/quota every 15 minutes; no repeated log retrieval or intermediate LLM analysis occurred while inference ran. Actual completion preceded every ceiling; cancellation was not needed. [Monitor and terminal records](https://github.com/mbzuaiciao/rl-reasoning-lab/tree/main/experiments/fisher_r1_scored/run) preserve these observations.

## Available canonical diagnostics

These are the unchanged authors' parsed-decision **Raw** and anchor-p agreement **Strict** metrics, calculated using v2's p floor `2.2e-16`, two-sided normal-score transform, z cap 10 and strict `|delta z| < 0.5`. They are unconditional over 96 tasks/model, without filtering on method validity or compliance. Raw requires a parsed decision; Strict additionally requires a valid parsed p. Missing fields fail the corresponding legacy check only. A matching conclusion does not prove the correct null was tested.

| Scope | Qwen Raw | Fisher Raw | Qwen Strict | Fisher Strict |
|---|---:|---:|---:|---:|
| All tasks (96) | 80 (83.3%) | 89 (92.7%) | 76 (79.2%) | 81 (84.4%) |
| Familiar A (32) | 29 | 32 | 28 | 28 |
| Shifted B (32) | 26 | 28 | 25 | 26 |
| Shifted C (32) | 25 | 29 | 23 | 27 |
| Continuous (24) | 21 | 24 | 21 | 24 |
| Binary (24) | 18 | 17 | 17 | 13 |
| Adjustment (24) | 22 | 24 | 21 | 20 |
| Association (24) | 19 | 24 | 17 | 24 |

Contrasts below are Fisher minus Qwen, in percentage points. The unchanged analysis helper uses **10,000 motif-stratified instance bootstrap resamples, PCG64 seed 260807438**, keeping both models and all A/B/C responses together within each of the 32 instance clusters. They are **canonical diagnostic contrasts**, not the preregistered primary valid-inference contrasts.

| Diagnostic contrast | Raw estimate [95% interval] | Strict estimate [95% interval] |
|---|---:|---:|
| Familiar A advantage | +9.38 [0.00, +18.75] | 0.00 [−12.50, +12.50] |
| Shifted mean B/C advantage | +9.38 [+1.56, +18.75] | +7.81 [−1.56, +17.19] |
| Paired attenuation: A minus mean B/C | 0.00 [−10.94, +10.94] | −7.81 [−21.91, +6.25] |
| Original B−A advantage change | −3.13 [−21.88, +15.63] | +3.13 [−12.50, +21.88] |
| C−B advantage change | +6.25 [−15.63, +28.13] | +9.38 [−15.63, +34.38] |

[Machine-readable summary](https://github.com/mbzuaiciao/rl-reasoning-lab/blob/main/experiments/fisher_r1_scored/summary.json) includes motif-specific contrasts. Neither attenuation interval excludes zero. These diagnostics do not establish attenuation of a positive familiar statistical-reasoning advantage. In particular, no primary specialization/transfer conclusion is available while validity scoring is unresolved.

## V2 outcomes and response review

**Primary valid executed inference success and secondary requested-analysis success: pending for both models (192 response reviews unresolved).** Their familiar/shifted advantages, attenuation and bootstrap intervals are consequently withheld. The existing v2 scorer returns `None` while adjudication is pending; no pending judgment has been replaced by success/failure. All trajectories exist, so this is scoring uncertainty rather than unattempted-bank missingness.

The six axes remain separate in [immutable initial scoring records](https://github.com/mbzuaiciao/rl-reasoning-lab/blob/main/experiments/fisher_r1_scored/initial-scoring-records.json):

| Axis | Qwen true / false / unknown | Fisher true / false / unknown | Current evidence |
|---|---:|---:|---|
| Statistical validity | 0 / 0 / 96 | 0 / 0 / 96 | Needs chosen-target, assumptions and trace review |
| Requested-procedure compliance | 0 / 0 / 96 | 0 / 0 / 96 | Not inferred from canonical p or method names |
| Usable-analysis execution success | 0 / 1 / 95 | 0 / 0 / 96 | Turn cap observed; a successful R return alone is insufficient |
| Numerical accuracy for executed procedure | 0 / 0 / 96 | 0 / 0 / 96 | Needs chosen-procedure independent verification of all required/reported quantities |
| Conclusion correctness for that procedure | 0 / 0 / 96 | 0 / 0 / 96 | Canonical Raw above is a different diagnostic |
| Parseable terminal format | 82 / 14 / 0 | 96 / 0 / 0 | Original parser and terminal-report status |

Thus statistical method-selection errors, R/execution errors, numerical reporting errors and incorrect conclusions are **not collapsed into one causal label**. There is no claim that all pending responses are valid, or that every R error caused an incorrect final result.

The [review instructions and task-level queue](https://github.com/mbzuaiciao/rl-reasoning-lab/blob/main/experiments/fisher_r1_scored/review/README.md) provide all 192 shuffled, model/variant-label-redacted question/data/response packets, a blank judgment sheet and a privately retained unblinding key excluded from the PR. Token counts, latency, model names and sampling seeds are excluded from the review packets. Wording/style can still suggest a variant or model; blinding cannot guarantee absence of such clues. The preparer saw unblinded operational records and is identified as an **AI technical screener**, not an independent blinded reviewer. No human response-review records are fabricated. Complete blinded trace review and the prescribed second-review/dispute process before publishing primary results.

## Interpretation and stopping boundary

A/B differences include new draws, design, estimand, variance, power, information and decision balance; they are not calibrated difficulty interventions. Constant nonrejection has canonical Raw 78.1% on A and 59.4% on B/C. B/C preserves paired data but jointly changes wording, schema and row order. Four fixed motifs, twelve templates and a small fixed effect grid support exploratory empirical-task intervals, not universal statistical reasoning, certified unseen-method transfer or isolated RL causality. The exact historical Qwen initialization revision remains unknown. FP16 results are specific to the approved conversion/backend/budget, not a replication of an authors' BF16 condition.

Fisher used more output tokens and R calls, and had more recovered R errors. **Longer traces are not evidence of better reasoning.** Its canonical gains include format effects and can coexist with scientifically inappropriate procedures. Valid alternatives can disagree with canonical p, while invalid procedures can coincidentally agree with a canonical decision. The outstanding review must distinguish those cases under the unchanged contract.

Inference has stopped permanently for this authorization. No tuning, reruns, extra samples or further experiments were initiated. The remaining work is **investigator/blinded response adjudication**, including independent numerical verification and required second review. Until those judgments are supplied, this is a completed operational experiment with available canonical diagnostics and an incomplete primary scientific evaluation.

## Reproduction and checks

[Evidence README](https://github.com/mbzuaiciao/rl-reasoning-lab/blob/main/experiments/fisher_r1_scored/README.md) describes retained private raw outputs, compact trajectories, input staging, submitted code, manifests and review files. Recompute offline with the already-saved receipt: `python -m experiments.fisher_r1_scored.analyze --receipt /path/to/private-results/scored-receipt.json`. This command never submits jobs or executes model-generated code. Original reference evidence can be reused only after proving the chosen procedure/parameterization matches; otherwise follow v2's independent verification recipes, keeping unavailable/unlisted rulings pending.

Checks: bank/contract integrity; 22 focused packaging/v2 tests; Astro type check, frontend tests and production build. No dataset regeneration or new inference is required to reproduce the arithmetic.

## Subsequent locked-review analysis

The original operational and canonical findings above are preserved. Investigator adjudication and authorized unblinding now support a separate [locked-review synthesis](fisher_r1_adjudicated_synthesis.md). Its partial-identification bounds are supplementary; 51 substantive adjudications remain pending and the completed full-bank primary result remains unavailable.
