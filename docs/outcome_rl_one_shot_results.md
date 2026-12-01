# Outcome-RL one-shot technical probe

November 30, 2026 (PST). Based on merged PR #51, main `4310c9d`.

**STOPPED — feasibility NOT_ESTABLISHED.** The only authorized attempt failed its frozen reference-integrity check before model loading, inference or training. Zero completions, zero generated tokens and zero optimizer updates. Resources were released within budget; no retry or subsequent pilot was initiated.

## Pre-execution operational amendment

The investigator explicitly authorized exactly one execution in this chat, accepted residual free-quota overrun risk, and replaced guaranteed resource release with an actively monitored operational budget. This decision is recorded before submission in `operational_amendment.json`; historical preparation/staging documents describe the prior authorization boundary. The original freeze, scientific configuration, checkpoint revision, reward R_B=D, prompts, seeds and feasibility criteria remain unchanged. GPU compatibility, memory, throughput and numerical stability are empirical objectives. There is no retry, tuning, resampling, paid fallback or A/B pilot authorization.

The target remains 7,200 device-seconds: at most 60 minutes for **two allocated T4s**, including the idle card, bootstrap and release. Kaggle native timeout is 3,000 seconds (50 minutes); the operator monitors at 30-second intervals and requests cancellation by 3,300 seconds (55 minutes) from submission, or immediately on failure/resource concerns. A submission timestamp conservatively precedes allocation. Cancellation latency and platform accounting are not guaranteed. The cooperative runner reserve remains 120 seconds. Terminal status, quota reservation and provider runtime will be audited separately.

Planning forecast (not a measured upper bound): load/bootstrap 420 s; diagnostics 768 s; training generation/backward/updates 1,068 s; save/reload 120 s. Total 2,376 s (39.6 min); with 25% contingency and 120 s reserve, **3,090 s / 51.5 min / 1.717 device-hours**. Generation assumes 8 aggregate output tokens/s for the 12,288-token cap, below the unrelated historical 16.7 tokens/s; training adds 300 s for two backward/update steps. Setup allows substantially more than the staged CPU restore/import/hash illustration of 128 s. GPU performance remains unknown; slow work will be stopped, not accommodated by changing settings. A 50-minute native timeout may truncate the contingency tail deliberately to prioritize release.

The execution wrapper only restores the hash-verified existing environment, embeds the frozen small source files, samples both cards with standard `nvidia-smi`, and invokes the existing entry point once. It does not install packages, download weights or implement a trainer, sampler or optimizer. Network access is disabled in the requested notebook. The exact submitted wrapper, metadata, admission, hashes, quota and monitoring receipts will accompany results.


## Observed execution and failure

The private [Kaggle version 1](https://www.kaggle.com/code/chingchao/outcome-rl-technical-probe-one-shot/1) was submitted at **17:28:43.805 PST**, accepted at 17:28:45.559, session **376450836**. Exactly one submission and one runner invocation are recorded. Pre-execution amendment commit **`8c58a0e`** predates submission. The original freeze digest remains `4e1e92f2cb8b1b0994cf9c0e588b8265e1d075f5ff9e8fb925a281d38f02ccd7`; the original runner, configuration, prompts, references and qualified verifier are unchanged. Published source bytes independently match the submitted SHA-256 `8a816af66278ea0e93df535e254202b3b906909a759efabf21296e62687a0f5a`.

Initial `nvidia-smi` identifies two **Tesla T4, 15,360 MiB each**, driver **580.178.04**. The staged environment archive matches the PR #51 digest exactly and restores in **70.887 s**. The wrapper's file-size sum is **7,416,139,768 bytes** (6.907 GiB), within the unchanged 12-GiB unpacked bound; this sum differs from the CPU staging receipt's footprint measurement and is reported separately. There were no package installations, dependency substitutions or model-weight downloads.

Bootstrap started at 17:28:56.970. Runner invocation began at 17:30:32.083 and returned exit 1 by 17:30:35.226, about **3.14 s** later. Bootstrap itself took **98.256 s**. The retained [runner traceback](../experiments/outcome_probe/execution/receipts/remote/runner.log) ends:

```text
validate_cpu() -> load_bank()
ValueError: Reference drift; stop for review
```

The stop is the pre-existing exact comparison `asdict(reference(summary)) != item["reference"]`. It happens before the runner's package-version checks, current mounted-checkpoint hash verification, training-library imports, CUDA compatibility checks or model/trainer construction. The qualified verifier's SciPy import occurs through the CPU helpers; this is not a training-stack import. No `probe-output` result/adapter was created because failure predates its creation.

The log does **not** identify the input, field, recomputed value or numerical discrepancy. A last-bit platform difference is a possible explanation, **not an established diagnosis**. Neither material statistical disagreement nor harmless rounding has been demonstrated. No tolerance, reference, scientific setting or frozen source was repaired; no further remote calculation was run to diagnose around the stop. This reference-integrity failure is referred to the investigator.

## Feasibility gates and observed denominators

| Prespecified gate | Observation / outcome |
|---|---|
| Complete workload / exactly two updates | **0/64 responses, 0/16 groups, 0/2 updates; not met** |
| Finite loss and gradients | No losses or gradients; NOT_ESTABLISHED |
| Adapter change and exact reload | No adapter constructed or saved; NOT_ESTABLISHED |
| GPU training compatibility and FP16 stability | Checks/model execution not reached; NOT_ESTABLISHED |
| Memory fit ≤12.5 GiB | Six NVML samples/card show 0 MiB used; no model allocation, so training fit is NOT_ESTABLISHED |
| F≥58/64; truncated≤3/64 | Zero observed diagnostic and training responses; rates undefined, NOT_ESTABLISHED |
| D=13–57/64; E=7–57/64 | Zero observed responses; rates undefined, NOT_ESTABLISHED |
| Mixed reward groups ≥4/16 | Zero groups; fraction undefined, NOT_ESTABLISHED |
| Runtime / throughput | Restore measured; generation/update/save throughput unobserved, NOT_ESTABLISHED |

The telemetry has an expected gap during archive hashing/restoration; sampling occurs initially and around the child process, not continuously through bootstrap. Zero sampled GPU memory is not a memory qualification. Diagnostics d09–d16 and both update batches d01–d08 all have observed denominator **0**. Missing responses are never converted to zero accuracy or omitted to pass a gate. The 51.5-minute planning forecast was not tested end to end; this failed bootstrap supplies no new training-runtime forecast.

## Shutdown, actual accounting and budget compliance

An immediate cancel-session request was issued at **17:30:58.589 PST** after the failure appeared in the live log, returning at 17:30:58.962. API status was initially `CANCEL_REQUESTED`; that state was not accepted as release proof. The adapted monitor's `terminal.json` captures this intermediate state; the operator continued separate API/browser checks until release. First retained terminal **ERROR** evidence is **17:34:13.449 PST**, with zero reserved time. A second snapshot at **17:35:57.295** has the same settled quota usage and terminal ERROR. Authenticated browser Active Events independently shows **Failed**, version 1, GPU T4×2 and **0 Active Events**.

| Accounting quantity | Observed value |
|---|---:|
| Free quota used before submission | 12,768.083 provider quota-seconds |
| Stable free quota used after release | 12,874.486 provider quota-seconds |
| **Settled increment** | **106.403 provider quota-seconds** |
| Two-card conversion of that increment | **212.806 device-seconds = 0.059113 device-GPU-hours** |
| Conservative submission → first confirmed terminal interval | 329.644 wall seconds |
| **Conservative two-card consumption upper bound** | **659.288 device-seconds = 0.183136 device-GPU-hours** |
| Approved operational budget | 7,200 device-seconds = 2 device-GPU-hours |
| Paid scaling / reserved time after release | Disabled / 0 seconds |
| **Budget overrun observed** | **No** |

Raw provider quota units are retained rather than silently relabeled device-hours. The two-card conversion counts both allocated T4s and is the best provider-accounted estimate; exact physical allocation-start/release timestamps and a per-device billing ledger were not exposed. The conservative submission-to-terminal bound does not depend on assuming quota units are device-hours, and is below the approved ceiling. The live counter temporarily reached 12,900.525429 seconds before settling downward; final accounting, not that provisional value, determines the reported increment. The browser's “0 second run” label is also not used as a cost measurement.

Native timeout and monitored 55-minute deadline were configured but did not trigger: the reference failure prompted early shutdown. This run demonstrates an early cancellation/release observation, not a guaranteed maximum release latency or successful timeout under a hung CUDA call. The remaining free quota is approximately **26.424 provider quota-hours**. No paid compute was used.

## Evidence and review boundary

[Results/accounting](../experiments/outcome_probe/execution/receipts/results.json), [attempt/session identity](../experiments/outcome_probe/execution/receipts/attempt.json), [pre-run quota](../experiments/outcome_probe/execution/receipts/quota-before.json), [settled quota](../experiments/outcome_probe/execution/receipts/quota-final.json), [cancellation request](../experiments/outcome_probe/execution/receipts/failure-cancellation.json), [monitor history](../experiments/outcome_probe/execution/receipts/monitor.jsonl), [bootstrap receipt](../experiments/outcome_probe/execution/receipts/remote/execution-receipt.json), [sampled GPU telemetry](../experiments/outcome_probe/execution/receipts/remote/nvml.jsonl), [published metadata](../experiments/outcome_probe/execution/receipts/published-metadata.json) and [freeze audit](../experiments/outcome_probe/execution/receipts/freeze-audit.json) retain compact evidence. Exact submitted source and its payload digest are versioned; large environment/model artifacts remain on Kaggle. Signed download URLs and credentials are excluded. Output enumeration hit provider rate limits because the restored environment was also present in notebook output; the small runner log was instead retained through Kaggle's existing output viewer/download facility. These retrieval requests did not execute another probe.

**127 focused CPU tests pass**. They verify the original scientific freeze/configuration, qualified verifier, operational admission and failure boundaries. Workstation validation passed before launch but did not substitute for the remote reference-integrity check, which failed. No unrelated full research suite or production-data generation was run. No applicable repository or parent AGENTS.md was found; the current host instructions were read and empty.

The one-shot authorization is **consumed**. Stop for investigator review of the reference discrepancy and failed technical qualification; no retry, tuning, reference relabeling or A/B pilot is authorized by this report. This attempt establishes neither training feasibility nor any scientific RL effect. The included Codex allowance is not exposed by the tools; no exhaustion signal or paid-credit purchase/top-up was observed.
