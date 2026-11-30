# Outcome-only RL technical probe: CPU preparation

November 30, 2026 · [Issue #49](https://github.com/mbzuaiciao/rl-reasoning-lab/issues/49) · based on main `c1aea8b`, [design PR #46](outcome_rl_evidence_design.md) and [verifier PR #48](statistical_verifier_qualification.md).

**CPU preparation passes; GPU execution remains BLOCKED.** This PR supplies only 16 development inputs, a candidate standard-library trainer configuration/entry point, fixture tests and a prospective bounded procedure. No model weights were downloaded, training packages installed, model inference or optimizer updates executed, Kaggle jobs submitted, or GPU resources allocated. It establishes neither training feasibility nor a scientific RL effect. Stop for investigator approval; no automatic pilot escalation.

## Development inputs and references

[development.json](../experiments/outcome_probe/development.json) contains exactly 16 authored sufficient-statistic inputs and private-to-the-reward reference fields. [prompts.json](../experiments/outcome_probe/prompts.json) contains the exact policy-visible message lists. Only those messages are rendered to the policy; identifiers, reference values, realized-decision cells and stage labels are not included. The shared instruction names both allowed test/decision enums; the question states study design, rather than the chosen test label. Means and sample SDs are the exact displayed inputs; effects, SEs, statistics, p-values and answers are not supplied.

All samples have n=12, the memo's smallest proposed size and a size exercised by PR #48. Gaussian/equal-population-variance assumptions are explicit; independent realized sample SDs can differ. Paired inputs have nonsingular correlation .5. Fixed offsets 10–46, both signs and varied SDs avoid a single absolute-effect threshold determining the answer. Each method × realized-decision cell has four inputs, two per stage and one per sign in each stage. Constant decision, method-only, sign-only and n-only rules achieve 50% on this bank. Sixteen authored cases cannot establish absence of every shortcut; numbers/offsets remain learnable and the bank is not representative. No template search, model-based selection, production-bank generation or parameter sweep was performed.

The inputs are within the **per-method component ranges** exercised by the qualified fixtures, with positive/nondegenerate derived quantities. This conservative interpolation check is not a mathematical certificate of an entire Cartesian parameter domain. To avoid relying on that inference alone, cached **WebR 0.6.1 / actual base R 4.6.0** independently checked every development input. [check_development.mjs](../experiments/outcome_probe/check_development.mjs) constructs centered sample-SD-one orthogonal vectors u/v; paired Y uses `rho*u + sqrt(1−rho²)*v`. It reconstructs the displayed means/SDs/correlation and calls R `t.test`, without importing Python reference formulas. These are small development-only arithmetic witnesses, not random Gaussian draws or a production dataset.

All 16 reference decisions agree with R. Maximum input discrepancy is **2.00e−15** and maximum effect/SE/t/df/p discrepancy **1.18e−14**, below 1e−8. The [R table](../experiments/outcome_probe/cpu_validation/development_r.tsv) and [runtime/source hashes](../experiments/outcome_probe/cpu_validation/runtime.json) are retained. [freeze.json](../experiments/outcome_probe/freeze.json) pins prepared inputs, configuration, source and evidence; validation also checks the unchanged verifier/contract hashes against PR #48 qualification. Any reference drift/disagreement stops preparation/execution rather than relabeling a task.

The exact unrounded references are in the bank and R table; p below is displayed to nine places solely for review. Decision is strict unrounded p<.05. Every p lies in the memo's .005–.04 or .06–.50 bands.

| ID | Role | Method | X−Y | SD X / Y | p | Reference decision |
|---|---|---|---:|---|---:|---|
| d01 | update | pooled | 1.10 | 1 / 1 | .013242786 | reject |
| d02 | update | paired | −.40 | 1 / 1 | .193307053 | fail to reject |
| d03 | update | pooled | −.95 | 2.2 / 1 | .187049721 | fail to reject |
| d04 | update | paired | .40 | .5 / .5 | .018185272 | reject |
| d05 | update | paired | −.45 | .5 / .5 | .009790219 | reject |
| d06 | update | pooled | .90 | 2 / 1 | .177157494 | fail to reject |
| d07 | update | paired | .35 | 1.1 / 1.1 | .293900217 | fail to reject |
| d08 | update | pooled | −1.20 | 1.1 / 1 | .010524828 | reject |
| d09 | diagnostic | pooled | .65 | 1.3 / 1 | .183627663 | fail to reject |
| d10 | diagnostic | paired | .50 | .6 / .6 | .014791556 | reject |
| d11 | diagnostic | paired | −.45 | 1.15 / 1.15 | .202430498 | fail to reject |
| d12 | diagnostic | pooled | .80 | .75 / 1 | .037263898 | reject |
| d13 | diagnostic | paired | .40 | 1.05 / 1.05 | .213755164 | fail to reject |
| d14 | diagnostic | pooled | −.80 | .75 / 1 | .037263898 | reject |
| d15 | diagnostic | paired | −.45 | .55 / .55 | .016247715 | reject |
| d16 | diagnostic | pooled | −.55 | 1.2 / 1 | .235488015 | fail to reject |

These inputs, their sign/scale/wording variants and their reference information are **development-only forever**; exclude them from future held-out scientific evaluation. Some cases intentionally share arithmetic structure; they are not 16 independent population draws. Only this bounded bank is authorized for preparation.

## Candidate configuration and actual update workload

[config.json](../experiments/outcome_probe/config.json) pins `Qwen/Qwen2.5-1.5B-Instruct@989aa7980e4cf806f80c7fef2b1adb7bc71aa306`, including its tokenizer/template, and candidate Python 3.11, Torch 2.8.0 with CUDA 12.8, Transformers 4.56.2, PEFT 0.17.1, TRL 0.22.2, Accelerate 1.10.1, Datasets 4.1.1, NumPy 2.2.6 and SciPy 1.16.3. Python patch version, transitive wheel lock and actual Kaggle image/driver are unresolved. These packages were **not installed or imported** for training validation.

Static evidence in [api_audit.json](../experiments/outcome_probe/api_audit.json) records tagged source URLs/hashes and confirms all configured argument names exist. Candidate direct dependency ranges are consistent: [TRL's metadata](https://github.com/huggingface/trl/blob/v0.22.2/setup.cfg), [Transformers' dependency table](https://github.com/huggingface/transformers/blob/v4.56.2/src/transformers/dependency_versions_table.py), [PEFT metadata](https://github.com/huggingface/peft/blob/v0.17.1/setup.py), and [official Torch wheel variants](https://pytorch.org/get-started/previous-versions/). This is source/metadata evidence, **not** a resolver/import/runtime compatibility result.

Candidate settings: frozen FP16 base, FP32 q_proj/v_proj LoRA rank 8/alpha 16/dropout 0, AdamW at 1e−5, clip .2, gradient norm cap 1, no warmup/weight decay, constant LR, response-token loss, constant-cap `dr_grpo` normalization, group-mean centering without reward-SD scaling, reference KL .01. No vLLM, paged generation, critic, quantization, custom trainer/sampler/optimizer, SFT, reward shaping or resampling. Standard Transformers generation uses temperature 1, top-p 1, no top-k filtering, 192 new tokens, native EOS and no tools. Truncated outputs are retained in the loss (`mask_truncated_completions=false`); they still receive the qualified independent D/E/F evaluation.

The [pinned GRPO source](https://github.com/huggingface/trl/blob/v0.22.2/trl/trainer/grpo_trainer.py) supports adapter-disabled reference log-probabilities without a second base model. The candidate runner asserts this sharing path, FP32 adapter dtype and one training process. Source support does not establish T4 FP16 numerical stability, gradient-scaler behavior, SDPA/checkpointing interaction, memory fit or reliable adapter save/reload. Loss/gradient checks and recorded adapter maximum/L2 change are prospective gates; none has been measured.

The batch/step mismatch is resolved explicitly:

1. **Diagnostic first:** d09–d16 in fixed order, four sampled completions each, seed **49001**. These 32 outputs never enter an optimizer update. The initial zero-output LoRA adapter has not been updated.
2. **Update 1:** d01–d04, four completions each. Generation batch 16, microbatch 1, accumulation 16: **one** optimizer update.
3. **Update 2:** d05–d08 under the resulting policy, four completions each: at most **one** additional update. Training/data seed **49002**, no dataset shuffle, one update pass per generation batch.

Maximum: **64 completions / 12,288 generated tokens / two optimizer updates**. Only 32 completions from eight prompts feed training. Pinned TRL's repeat sampler buffers each 16-completion generation batch and splits it across 16 microbatches. The runner checks exact callback IDs/order and refuses a third batch or any resampling. Early EOS reduces actual tokens; remaining slots are not refilled. No post-training generation or greedy accuracy comparison is added. Saving and reloading the adapter uses the same base with a second small adapter, with exact state comparison and no extra decoding.

These are mixed-stage technical observations, not a paired unchanged-versus-trained accuracy experiment. Overall D/E rates cannot establish improvement or degradation; report stages and generation batches separately.

## Reward and prospective gates

[probe.py](../experiments/outcome_probe/probe.py) calls the **unchanged qualified verifier v1.0.0**. R_B is D only; evidence/format never shape the reward. D/E/F, J/U, consistency and field checks are retained for every completion. Four rewards form one prompt group; constant groups get zero centered policy advantage and are not replaced. Two successive training batches with >90% zero-variance groups stop the run; with four groups/batch this means all four are constant in both batches. Reference KL remains separate from the outcome advantage.

All gates are prospective, evaluated only after the **complete** fixed 64-response/16-group workload. A partial or interrupted run is NOT_ESTABLISHED; observed denominators/counts remain visible and missing attempts are never silently removed to pass a gate.

| Gate | Prespecified measurement |
|---|---|
| Complete workload | 64 responses, four per each of 16 fixed prompts; exactly two successful optimizer steps for technical update qualification |
| Finite training | Two finite logged losses and two finite-gradient checks after unscale/clipping; skipped FP16 optimizer steps fail |
| Adapter | Finite saved parameters, nonzero measured parameter change, exact reload state comparison; no new inference |
| Memory | Max sampled NVML peak across **all allocated cards** ≤12.5 GiB; allocator reserved peak guarded and recorded separately |
| Complete format | F≥90% over 64, i.e. at least **58** |
| Truncation | No native EOS before cap, measured from actual token IDs; ≤5%, i.e. at most **3/64**; F=0 for explicit truncation |
| Decision D | [.2,.9] over all 64: **13–57** correct |
| Required evidence E | [.1,.9] over all 64: **7–57** correct |
| Mixed-reward groups | ≥25% over 16 groups: at least **4** groups contain both 0 and 1 |

The report retains individual stage/response/group records, so aggregation does not hide which policy produced an output. Full logging must remain available. Sampling NVML peaks does not certify an instantaneous global maximum; the safety margin and allocator checks do not remove this measurement limit. Loss is checked at logging boundaries; gradients are checked before an update. OOM, nonfinite state, version/grouping mismatch, missing telemetry, work deadline or cap violation stops without retry/tuning. A gate miss is a feasibility finding, not evidence for/against the scientific hypothesis.

## Resource admission and the 0.5-device-hour ceiling

**Current unknowns:** actual free Kaggle quota, image/package compatibility, local pinned checkpoint availability, end-to-end timing, native rendered token counts and a verified resource-release mechanism. Historical unspent quota is not current availability or authorization. Model/tokenizer loading is local-only, offline and safetensors-only, with checkpoint revision/file hashes verified from a separately approved provenance manifest. The runner checks native prompt lengths before loading weights and refuses >1,024 tokens instead of truncating a prompt. CPU validation checked text/messages, not native token lengths.

Estimated requirements from the memo: 2.88 GiB FP16 base; 1,089,536 LoRA parameters (~17.4 MB FP32 weights/gradients/Adam states); approximately 8–12 GiB working memory remains an **unverified allowance**. Standard GRPO generates 16 rows concurrently even though its training microbatch is one: at a full 1,216-token context, KV alone is roughly **532 MiB**, rather than the four-row diagnostic group's 133 MiB. Activations, logits, reference passes and allocator behavior are unknown. Plan ≥8 GiB host RAM provisionally, 10 GB staged artifacts and 5 GB working storage; actual environment/wheel sizes must be checked. No infrastructure expansion or paid fallback is proposed.

Output-only sensitivity: at the prior unrelated 7B run's 16.7 tokens/s, 12,288 output tokens take **736 s**; at 8 tokens/s, **1,536 s**. This is not a measured throughput for this candidate. Startup, hash verification, loading, prefill, two backward/update steps, save/reload and release are additional. At 16.7 tokens/s, two allocated T4s already exceed admission after 25% contingency and the shutdown reserve, even before those additional costs. One T4 may still fail admission; no model-size speedup or end-to-end forecast is assumed.

The hard cap is **1,800 device-seconds**, counted from provider allocation start through confirmed resource release, including boot, idle cards, save and shutdown. One allocated T4 means at most 1,800 wall seconds; two means 900 even when this single-process runner exposes/uses only one card. Configure `CUDA_VISIBLE_DEVICES=0`; do not use `torchrun` or Accelerate multi-process launch.

Required external enforcement before any allocation proposal can be admitted:

1. Verify a **current free-only** quota check, actual allocation device count and provider allocation-start timestamp; paid scaling must be disabled. Count all allocated cards, not only visible cards.
2. Establish an independent provider-side deadline or external Stop Session controller that can release the allocation by `allocation_start + 1800/device_count`. It must remain effective if Python/CUDA hangs. Verify its cancellation/release latency bound ≤60 seconds and record its identity/evidence. Schedule cancellation no later than the hard deadline minus that bound. **This PR does not supply or claim a working Kaggle controller.** If no such guarantee can be established, do not allocate or run.
3. Keep a **120-wall-second shutdown reserve**. Cooperative runner guards stop new work at hard deadline−120, but cannot release a Kaggle allocation or interrupt a blocked CUDA operation. A local process timeout alone is insufficient. The external controller remains responsible for release through the full deadline.
4. Admit only if `elapsed allocation wall + 1.25×remaining load/diagnostic/train/save-reload forecast + 120 <= 1800/device_count`. A missing credible forecast blocks execution. No dependency installation/weight staging is planned inside allocated GPU time; if any occurs, that time still counts and requires separate approval.
5. Independently sample NVML on every allocated card, retain first/last timestamps, counts and peak GiB, and confirm terminal resource release/quota usage. The runner's final status is **AWAITING_EXTERNAL_RELEASE_AUDIT**, even if its technical gates pass; the final cost/release audit must confirm ≤0.5 device-hours before declaring the bounded run complete.

[admission.example.json](../experiments/outcome_probe/admission.example.json) is deliberately non-admissible. The runner checks approval/evidence records, package versions, recent quota timestamp, allocation clock, forecast and local hashes before heavy imports/model work. Flags in an admission file are operator attestations, not independent verification; setting booleans is not evidence that a controller works. No current admission or execution authorization exists.

## Commands, checks and approval boundary

CPU-only commands used with the existing cached verifier environment (no training installation):

```sh
python -m experiments.outcome_probe.probe
python -m pytest tests/test_outcome_probe.py tests/test_statistical_verifier.py -q
ruff check experiments/outcome_probe tests/test_outcome_probe.py
ruff format --check experiments/outcome_probe tests/test_outcome_probe.py
node --check experiments/outcome_probe/check_development.mjs
```

The first command rechecks retained R evidence and freeze hashes; it does not rerun R or import training libraries. To repeat the independent CPU R check using an already installed WebR 0.6.1 module, run `node experiments/outcome_probe/check_development.mjs /absolute/path/to/webr/dist/webr.mjs /tmp/new-development-r-check` and review its table/hashes without replacing the freeze automatically.

**Prepared future command, do not execute without separate approval and real admission:**

```sh
CUDA_VISIBLE_DEVICES=0 python -m experiments.outcome_probe.run \
  --admission /approved/admission.json \
  --checkpoint /approved/materialized-qwen-snapshot \
  --output /approved/new-probe-output \
  --telemetry /approved/live-nvml-summary.json
```

The snapshot manifest names the exact checkpoint/revision and SHA-256 of weights and relevant config/tokenizer files; use a materialized read-only snapshot, not escaping cache symlinks. The live NVML summary supplies `allocation_start_epoch`, fresh `last_sample_epoch` (within five seconds), `peak_gib_per_allocated_device` and `samples_per_allocated_device`, covering every allocated card. There is no Kaggle submission or package-install command in this preparation.

Validation: **120 CPU tests pass** (33 new probe fixtures + 87 unchanged verifier tests); Ruff lint/format and Node syntax checks pass. The report renders and its relative links resolve. Independent R checks agree on all 16 inputs. Validation reused cached Python 3.13.12/NumPy 2.2.6/SciPy 1.16.3, independently of the future Python 3.11 training candidate; an import audit confirms no training libraries were imported. Mock “PASS” results exist only inside tests and do not represent model output. Native tokenizer lengths, actual library imports, FP16 loss/gradients, peak memory, timing, adapter change/reload and resource enforcement are explicitly unverified. Fixed sampling seeds do not certify bitwise CUDA reproducibility. The full research suite was not invoked because it includes unrelated production data/calibration. No frontend source, historical experiment or qualified verifier file changed.

**Proposed investigator decision:** review the 16 inputs, diagnostic/update allocation, candidate configuration and stop procedure. Approve no execution until dependency/checkpoint availability (including any separately approved installation/staging), prompt lengths, quota, conservative forecast and independent release enforcement have evidence. Only then consider authorizing this exact one-shot free probe, with no retries, extra samples, SFT rescue or automatic pilot. If enforcement or budget cannot be established, retain no-go status.

No repository/applicable-parent `AGENTS.md` was found; the current host file was read and empty. The included Codex allowance is not exposed by the available tools; no exhaustion signal or paid-credit purchase/top-up occurred. This PR and its freeze are the preparation checkpoint. Stop for investigator review before execution.
