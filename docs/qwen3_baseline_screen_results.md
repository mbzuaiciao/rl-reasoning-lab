# Qwen3-4B inference-only baseline screen

December 1, 2026 (PST) · merged [PR #59](https://github.com/mbzuaiciao/rl-reasoning-lab/pull/59), main `daad1635c1defc2f08024b2926bce893fc7623d8`.

**NOT QUALIFIED: sampling protocol deviation, followed by early format-gate failure.** Exactly one submission produced **16/64 responses (4/16 groups)** before stopping. All 16 decisions were correct, but E=0/16 and F=7/16. These descriptive results cannot qualify the requested frozen screen because effective sampling was temperature **0.7**, top-p **0.8**, rather than 1/1. Resources are confirmed released; no repair or retry occurred.

## Authorized procedure and preservation

The investigator separately authorized **one** inference-only screen with a monitored target of **7,200 device-seconds**, accepting documented residual free-quota overrun risk. [Authorization](../experiments/qwen3_baseline_readiness/execution/authorization.json), [approval](../experiments/qwen3_baseline_readiness/execution/receipts/approval.json), [attempt identity](../experiments/qwen3_baseline_readiness/execution/receipts/attempt.json) and [published metadata](../experiments/qwen3_baseline_readiness/execution/receipts/published-metadata.json) retain the boundary. There was exactly one submission, with a 3,000-second native timeout and independent cancellation scheduled by submission+3,300 seconds. Both allocated T4s count, including the idle card; only card 0 is exposed to one model process. Internet is disabled. Existing staged runtime and exact pinned checkpoint/config/tokenizer artifacts are reused.

Checkpoint: `Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554`. The [freeze audit](../experiments/qwen3_baseline_readiness/execution/receipts/freeze-audit.json) verifies unchanged development messages/references, qualified verifier v1.0.0 and upstream identity evidence. The [published source hash](../experiments/qwen3_baseline_readiness/execution/receipts/submitted-source-sha256.json) matches the submitted source. The intended frozen, permanently development-only procedure was d01–d16 in order, four rows per prompt/call, seed 57001 once, temperature=1, top-p=1, top-k=0, min-p disabled, 192 new tokens, native template/EOS [151645,151643], no tools, repair, fence removal, model substitution or resampling. Planned denominator: **64 responses /16 groups**, at most 12,288 new tokens. This is exploratory readiness, not a controlled comparison with the incomplete prior configuration.

Before submission, commit `aef06a6` added only required interruption accounting and parameterized existing execution/monitor scripts. Returned native-EOS or ordinary token-cap rows are distinguished from deadline/other interruptions; in-flight IDs/slots are saved before generation. Interrupted rows/groups never count as completed, and existing verifier truncation metadata forces their F=0 while retaining any independently parseable D/E. Ordinary token-cap counts remain separate. Cooperative work stops 120 seconds before the native timeout. Sampling, reference/format tolerances, scoring logic and acceptance gates are unchanged. No execution repair, retry, dependency installation or training followed a failure.

## Sampling deviation and observed responses

The retained [runner log](../experiments/qwen3_baseline_readiness/execution/receipts/remote/runner.log) explicitly warns that temperature and top-p were replaced with model-specific defaults 0.7/0.8. The [exact Transformers 4.56.2 source](https://github.com/huggingface/transformers/blob/v4.56.2/src/transformers/generation/utils.py#L1570) confirms that global-default-valued fields in a supplied GenerationConfig fall back to model defaults before generation kwargs are applied. The PR #59 runner updated its config to 1/1 but supplied neither value as a generate keyword override. The same path applies to each call. [Source hash and diagnosis](../experiments/qwen3_baseline_readiness/execution/receipts/sampling-deviation.json) retain the evidence. This is a confirmed implementation error, not a retrospective choice to tune sampling.

Preflight was insufficient: its tests did not exercise the effective Transformers configuration merge. The deviation was discovered in the retrieved log **after completion**; it was not detected by the worker at the first generation. No further inference, repair, installation or retry followed discovery. Preserve all outputs, but do not claim successful protocol execution or a frozen-configuration model no-go from these data.

## Observed responses and gates

The [raw results](../experiments/qwen3_baseline_readiness/execution/receipts/remote/probe-output/results.json) retain **all 16 outputs** with token IDs and scores. [Independent reproduction](../experiments/qwen3_baseline_readiness/execution/receipts/observed-metrics.json) agrees with every qualified score. All outputs ended at native EOS; **ordinary token-cap truncations=0/16, deadline interruptions=0/16, other interruptions=0/16**. All four returned groups completed; no in-flight group remained. The other **48 responses/12 groups were never sampled**. There were **1,118 generated tokens**, including EOS. These are four authored development tasks with repeated draws, not 16 independent population cases.

| Prompt | D /4 | E /4 | F /4 | Reward vector |
|---|---:|---:|---:|---|
| d01 | 4 | 0 | 0 | 1,1,1,1 |
| d02 | 4 | 0 | 4 | 1,1,1,1 |
| d03 | 4 | 0 | 3 | 1,1,1,1 |
| d04 | 4 | 0 | 0 | 1,1,1,1 |

All 16 outputs are valid whole-response JSON. Nine report p with four decimal places instead of six, causing their F failures. Qualified evidence-field successes are test/effect/SE/statistic/p = **16/16/5/4/0**, each out of 16. J=0/16, U=16/16, and mixed groups=0/4. Decisions alone do not establish correct evidence. No precision repair or alternative credit is applied.

| Gate | Frozen requirement | Observed accounting | Outcome on this run |
|---|---|---|---|
| Complete workload | 64 responses /16 groups | 16 responses /4 groups | NOT MET |
| F | ≥58/64 | 7/16; best possible 7+48=55/64 | FAIL, mathematically impossible |
| Token-cap truncation | ≤3/64 | 0/16 | Full-workload gate NOT ESTABLISHED |
| D | 13–57/64 | 16/16 | Full-workload gate NOT ESTABLISHED |
| E | 7–57/64 | 0/16 | Full-workload gate NOT ESTABLISHED |
| Mixed D groups | ≥4/16 | 0/4 | Full-workload gate NOT ESTABLISHED |

After d03, F=7/12 could still reach 59/64. After the fourth simultaneous four-row call, its maximum fell to 55/64, the **first completed-group boundary** at which a gate was impossible. The runner returned immediately without a fifth call. This verifies the mechanical early-stop rule, while the sampling deviation prevents prospective qualification of the requested protocol.

Missing/unobserved attempts are not fabricated wrong answers. A partial run cannot receive a full-workload PASS. Individual text/token IDs, native stop reasons, completion flags, D/E/F/J/U/field scores and group reward vectors are retained where returned. No supplementary parser or post-hoc sensitivity is applied.

## Resource consumption and confirmed release

Pre-submission quota: **13,058.61 /108,000 provider seconds used**, **94,941.39 seconds (26.3726 provider hours) remaining**, zero reserved, paid scaling=false. Queueing is retained in the accounting timeline; the conservative clock starts before submission and is never reset on allocation.

The provider queued the submission for roughly **37 minutes** before execution. Bootstrap ran for **252.29 seconds**, including **76.28 seconds** restoring the existing runtime. One runner invocation exited normally after the format stop. Sampled NVML peaks were **8.0400 /0 GiB**, with **146 samples per allocated T4**; driver 580.178.04, 15,360 MiB/card. No OOM or deadline stop was recorded. The four generation-plus-scoring groups took **20.5538 seconds** in total, about **54.39 aggregate generated tokens/s**. This measures only the observed short groups at the deviating sampling settings, not pure decode speed, full-workload timing or training viability.

| Accounting quantity | Result |
|---|---:|
| Final settled quota used | 13,318.563 provider seconds |
| Settled increment | **259.953 provider seconds** |
| Two-card conversion | **519.906 device-seconds = 0.144418 device-GPU-hours** |
| Submission → first confirmed terminal | 2,521.345 wall seconds |
| Conservative two-card upper bound, including queue | **5,042.691 device-seconds = 1.400747 device-GPU-hours** |
| Approved monitored target | 2 device-GPU-hours |
| Target overrun observed | No |

Submission was November 30 at **23:55:48.985 PST**. The last result was persisted December 1 at **00:37:19.503**, and first retained terminal **COMPLETE** was at **00:37:50.331**, before any native/monitored cancellation deadline. The monitor then exited; no cancellation was necessary. [Accounting](../experiments/qwen3_baseline_readiness/execution/receipts/resource-accounting.json), [monitor history](../experiments/qwen3_baseline_readiness/execution/receipts/monitor.jsonl), [terminal receipt](../experiments/qwen3_baseline_readiness/execution/receipts/terminal.json), and [follow-up release audit](../experiments/qwen3_baseline_readiness/execution/receipts/release-audit-final.json) retain evidence. Initial and follow-up audits agree on settled usage, COMPLETE, zero reservation and disabled paid scaling. The queued-session live-log endpoint returned a server error; status/quota monitoring remained available, the running-session stream later succeeded, and all persisted results/logs were retrieved.

Physical allocation/release timestamps and an itemized per-device billing ledger are not exposed by the API. Retain both settled provider-quota delta and conservative two-card submission-to-terminal accounting; do not present the latter as actual GPU busy time. Cancellation requested is intermediate. Terminal status plus zero reservation and the settled follow-up audit establish provider-reported release. NVML sampling, if available, is not an instantaneous peak certificate. Full training fit and future training viability remain unmeasured.

## Verification and investigator boundary

**156 focused CPU tests passed before submission**, including separate interruption/cap/EOS accounting and unchanged verifier/probe tests. Post-run checks independently reproduce retained scoring/counts and budget arithmetic, verify submitted source/payload/frozen-file hashes, and check documentation links. No applicable repository/parent AGENTS.md was found; `/Users/xq/.codex/AGENTS.md` was read and empty. Historical/scientific artifacts remain unchanged.

The one-shot authorization is consumed. No additional samples, prompt changes, model substitutions, automatic retries, training, paid compute or credit purchase/top-up occurred. Stop for investigator review regardless of outcome. No RL-effect or population-level capability claim is supported.
