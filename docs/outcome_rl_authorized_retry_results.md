# Outcome-RL investigator-authorized retry

November 30, 2026 (PST) · base main `9b470c0`, merged PR #53.

**STOPPED — technical training failure; feasibility NOT_ESTABLISHED.** The single authorized retry passed reference integrity and loaded/generated on the GPU, but failed its first backward pass. It produced 48/64 completions and completed 0/2 optimizer updates. Resource release is confirmed within budget; no further retry or pilot occurred.

## Separate pre-execution authorization

The investigator approved the numerical portability correction and explicitly authorized **exactly one retry**, after merger confirmation, of the original RL technical feasibility workload. [authorization.json](../experiments/outcome_probe/retry/authorization.json) records this separate authorization before submission. PR #52's failed session 376450836 and every prior result/source artifact remain unchanged. This authorization adds no automatic retry or A/B pilot.

The scientific freeze, development prompts/references, checkpoint revision, staged archive, R_B=D reward, hyperparameters, seeds, generation limits, update caps and feasibility criteria are preserved. The only corrected implementation is the approved PR #53 reference-integrity check. The effective configuration still uses the previously approved operational target of **7,200 device-seconds**, counting both allocated T4s even though only one is visible to the runner.

Existing Kaggle facilities and the unchanged PR #52 bootstrap/monitor are reused: native timeout **3,000 s**, 30-second status/quota monitoring, cancellation by **submission+3,300 s**, and immediate stop on failure/resource concerns/completion. Cancellation latency is not guaranteed; this is a monitored budget, not a release guarantee. Separate terminal API/quota/browser checks are required because CANCEL_REQUESTED is an intermediate state.

The retained planning estimate is load/bootstrap 420 s, diagnostics 768 s, training 1,068 s and save/reload 120 s: 2,376 s, or **3,090 s / 51.5 min / 1.717 device-hours** with 25% contingency and a 120 s reserve. The 8 aggregate-output-tokens/s assumption and 300 s update allowance remain unmeasured planning assumptions; PR #52 measured only early bootstrap. The native timeout deliberately precedes the contingency tail. No dependency installation or weight download is planned.


## Observed retry and failure

The private [retry notebook, version 1](https://www.kaggle.com/code/chingchao/outcome-rl-technical-probe-authorized-retry/1) was submitted at **18:09:13.718 PST**, session **376461542**, after the separate authorization commit **`1776285`**. Exactly one retry submission and one runner invocation occurred. The published source matches submitted SHA-256 `e10b34698abf58a04198425855bab1e2ea18072c9575018ac05add2a8ffb595d`. The [freeze audit](../experiments/outcome_probe/retry/receipts/freeze-audit.json) confirms the merged correction, original scientific files and previous artifacts are unchanged; the bootstrap and monitor are reused byte-for-byte.

Two allocated **Tesla T4s**, 15,360 MiB each, driver **580.178.04**, were observed. The existing environment archive matches its approved digest and restores in **71.757 s**; restored file-size sum **7,416,139,768 bytes**, within 12 GiB. No installation or weight download occurred. Bootstrap started at 18:09:26.781; the runner began at 18:11:00.526 and returned exit 1 by 18:12:23.501. Runner invocation time was **82.976 s**; total bootstrap-script time **176.721 s**. These timings include failed/incomplete work and do not establish an end-to-end training forecast.

The runner passed the corrected reference-integrity check, exact package checks, mounted-checkpoint hashes, CUDA 12.8 / one-visible-T4 / capability checks, native prompt-length cap, finite model parameters, FP16-base/FP32-adapter checks, and shared-reference/single-process assertions. Progress beyond these fail-closed checks is evidence they passed; individual measurements such as actual prompt-length and allocator-peak dictionaries were not persisted before the failure. Standard Transformers logged native token alignment (`bos_token_id=None`, `pad_token_id=151643`); no operator setting was changed.

All **32 diagnostic outputs** (d09–d16) and the first **16 training-batch outputs** (d01–d04) were produced in the prescribed order. The second batch d05–d08 was never generated. The [exact runner log](../experiments/outcome_probe/retry/receipts/remote/runner.log) records:

```text
torch.utils.checkpoint: None of the inputs have requires_grad=True. Gradients will be None
...
trainer.train() -> training_step -> accelerator.backward
-> scaler.scale(loss).backward -> torch.autograd.backward
RuntimeError: element 0 of tensors does not require grad and does not have a grad_fn
```

This is a first-backward-pass autograd failure, before any successful optimizer step. The retained [partial probe record](../experiments/outcome_probe/retry/receipts/remote/probe-output/probe.json) reports **updates=0, losses=[], gradient_checks=[]** and `STOPPED_NOT_ESTABLISHED`. No adapter change/save/reload qualification occurred. The checkpoint warning is relevant evidence, not a completed root-cause diagnosis. No code repair, gradient-setting change, hyperparameter adjustment or rerun was attempted. No OOM or nonfinite-state failure was observed; FP16 numerical stability remains unqualified.

## Partial observations and frozen feasibility gates

| Stage | Responses observed/planned | Tokens | D | E | F | Truncated | Mixed groups |
|---|---:|---:|---:|---:|---:|---:|---:|
| Diagnostic d09–d16 | 32/32 | 2,166 | 1/32 | 0/32 | 0/32 | 0/32 | 1/8 |
| First training batch d01–d04 | 16/32 total training planned | 1,063 | 1/16 | 0/16 | 0/16 | 0/16 | 1/4 |
| Total observed | **48/64** | **3,229** | **2/48** | **0/48** | **0/48** | **0/48** | **2/12** |

Outcome reward remains R_B=D: two rewarded outputs. J=0/48 and U=2/48. Only **4/48 responses are valid whole-response JSON** under the unchanged parser. Zero E/F is a result of the full qualified scoring contract, including parsing and evidence precision; it is not an independently isolated estimate of arithmetic ability. Every text, token count, stage, D/E/F/J/U/field score and group advantage is preserved. [Observed metrics](../experiments/outcome_probe/retry/receipts/observed-metrics.json) supplies exact counts and identifiers.

Both stages used an unupdated policy because no optimizer step completed. These rates cannot establish RL-induced improvement, degradation, or an A/B difference. The missing 16 responses remain missing; they are not counted as incorrect, filled in, resampled or omitted from the planned denominator.

| Frozen qualification gate | Observed outcome |
|---|---|
| 64 completions, 16 groups; exactly two updates | **Not met: 48 completions, 12 groups, zero updates** |
| Two finite losses and gradient checks | None recorded; NOT_ESTABLISHED |
| Adapter changed and exactly reloaded | Final measurement/save/reload not reached; NOT_ESTABLISHED |
| ≤12.5-GiB NVML peak across every allocated card | Sampled peaks **4.3271484375 / 0 GiB**, 83 samples/card; below limit for the observed partial work, full training fit NOT_ESTABLISHED |
| F≥58/64 | 0/48 observed; cannot reach 58 even if all 16 missing outputs were compliant; not qualified |
| Truncation≤3/64 | 0/48 observed; full-workload gate NOT_ESTABLISHED |
| D=13–57/64; E=7–57/64 | D=2, E=0 among 48; full-workload gates NOT_ESTABLISHED |
| ≥4 mixed groups among 16 | 2 among 12; full-workload gate NOT_ESTABLISHED |

The saturation rule did not trigger: only one training generation batch occurred, with one mixed group. The technical failure stopped execution first. NVML sampling covers both allocated cards around the child process, with a bootstrap hashing/restoration gap; it is not an instantaneous peak certificate. Allocator peak was not persisted. Generation works for this bounded partial workload; usable training, complete memory fit, gradient stability, adapter persistence and successful full-workload timing remain unestablished.

## Shutdown, resource-release evidence and cost

The first failure appeared in the streamed outer log; cancellation was requested at **18:13:16.415 PST**, returning at 18:13:16.751 with no API error. `CANCEL_REQUESTED` was treated as intermediate. The copied monitor stopped at that state, so the operator continued separate status/quota/browser checks. First retained terminal **ERROR** evidence is **18:15:34.776**, with zero reserved GPU time. A second audit at **18:16:59.514** confirms the same settled usage, terminal ERROR and paid scaling disabled. Authenticated browser Active Events shows **Failed**, version 1, GPU T4×2, and **0 Active Events**.

| Accounting quantity for this retry only | Value |
|---|---:|
| Quota used before / after | 12,874.486 / 13,058.610 provider quota-seconds |
| **Settled increment** | **184.124 provider quota-seconds** |
| Two-card conversion of settled increment | **368.248 device-seconds = 0.102291 device-GPU-hours** |
| Submission → first confirmed terminal interval | **381.058 wall seconds** |
| **Conservative two-card consumption upper bound** | **762.116 device-seconds = 0.211699 device-GPU-hours** |
| Fresh approved target | **7,200 device-seconds = 2 device-GPU-hours** |
| **Budget overrun observed** | **No** |

Raw quota units are preserved. Counting both allocated cards gives the best provider-accounted estimate above; exact physical allocation/release timestamps and a per-device billing ledger were not exposed. The independent submission-to-terminal bound is also below the approved target. Live quota temporarily reached 13,114.947780 before reconciliation; it is not substituted for settled accounting. The notebook's “0 second run” UI label is not used as a cost measure. Both the idle card and bootstrap are included; PR #52's separate historical consumption is neither erased nor charged silently against this fresh retry target.

Early technical failure and cancellation preceded the 50-minute native timeout and 55-minute monitored deadline. This does not demonstrate a guaranteed release latency or timeout under a CUDA hang. No paid compute was used; remaining free quota is approximately **26.3726 provider hours**.

## Review boundary and validation

[Authorization](../experiments/outcome_probe/retry/authorization.json), [attempt identity](../experiments/outcome_probe/retry/receipts/attempt.json), [pre-run quota](../experiments/outcome_probe/retry/receipts/quota-before.json), [settled terminal quota](../experiments/outcome_probe/retry/receipts/quota-final.json), [cancel receipt](../experiments/outcome_probe/retry/receipts/failure-cancellation.json), [monitor history](../experiments/outcome_probe/retry/receipts/monitor.jsonl), [bootstrap receipt](../experiments/outcome_probe/retry/receipts/remote/execution-receipt.json), [NVML samples](../experiments/outcome_probe/retry/receipts/remote/nvml.jsonl), [published metadata](../experiments/outcome_probe/retry/receipts/published-metadata.json), [results summary](../experiments/outcome_probe/retry/receipts/results.json) and exact submitted source retain the evidence. Existing notebook export capabilities were used; no new execution infrastructure was built. Compact output was retrieved with one index page, and the runner log through the existing output viewer/download facility. Large environment/model artifacts remain on Kaggle. Signed URLs and credentials are excluded.

**141 focused CPU tests passed before submission.** Post-run checks verify published source hashes, complete partial-record scoring/counts, independent budget arithmetic, evidence hashes, documentation links and unchanged scientific/prior-attempt files. No source, hyperparameter or scientific setting was changed for or after this attempt. No applicable repository/parent AGENTS.md was found; current host instructions were read and empty. No included-allowance exhaustion signal or paid Codex-credit purchase/top-up was observed; remaining allowance is not exposed to the tools.

The separate retry authorization is **consumed**. Stop for investigator review of the failed backward pass and observed response compliance. No further retry, preparatory repair, workload expansion, training, or A/B pilot is authorized by these results. This is a failed technical qualification, not a scientific result about outcome RL.
