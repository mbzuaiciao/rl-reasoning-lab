# Corrected Qwen3 readiness screen — valid NO-GO

December 1, 2026 (America/Los_Angeles). **NO-GO under the frozen format gate; conclude this configuration.** The single fresh attempt authorized by [Issue #78](https://github.com/mbzuaiciao/rl-reasoning-lab/issues/78) returned **16/64 responses (4/16 groups)** before F became mathematically impossible: **9+48=57/64 <58/64**. Observed **D=15/16, E=0/16, F=9/16**, one mixed group, zero truncations or interruptions. Corrected sampling is mechanically verified from executed source and the pinned library. Resources are confirmed released. No training, retry, repair or pooling of historical responses occurred.

## Authorization and unchanged procedure

Started clean in the persistent RLVR worktree, fetched current main `dc285e6`, and created `codex/rlvr-issue78-fresh-screen`. Applicable repository/ancestor AGENTS.md searches found none; `/Users/xq/.codex/AGENTS.md` was read and empty. Existing research work and all previous evidence are preserved. Reviewed the #57 protocol, #70 outcome and merged #62/#65/#69/#72 correction, qualification, staging and cancellation evidence. Reused the exact corrected payload, bootstrap and unchanged monitor; no new execution infrastructure, dependencies or redundant library qualification.

Issue #78 separately authorized **one** conditional fresh submission after allowance refresh. The prior #70 authorization remains consumed; its cancelled version 1/session 376718870 and all earlier nonconforming responses remain unchanged. This attempt is **version 2/session 376837558**, notebook `chingchao/qwen3-baseline-screen-corrected-one-shot`, with one accepted submission and one model-runner invocation. New approval/clocks/receipts are isolated under [issue78_run](../experiments/qwen3_baseline_readiness/execution/issue78_run/). No historical session ID was used by the new monitor.

Same `Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554`, pinned FP16/SDPA/runtime and native tokenizer/template/EOS; same 16 permanently development-only prompts in order × four fresh completions, seed **57001** once. `do_sample=True`, temperature **1**, top-p **1**, top-k **0**, min-p disabled, repetition penalty **1**, cache enabled, **192 new tokens**, qualified verifier **v1.0.0** and references unchanged. No tools, fence removal, repair, resampling, prompt/model sweep or alternative hardware. These are exploratory development results, not held-out evaluation, a controlled comparison with previous attempts, population capability estimates or RL effects.

## Admission, provenance and sampling conformance

Fresh authenticated provider evidence found **94,681.437 quota-seconds (26.3004 provider hours) remaining, zero reservation, paid scaling false**, no active status among the queried notebooks and unchanged version-1 staging metadata. Current required artifact names and pinned model-shard sizes were checked without new model/runtime downloads. Exact physical capacity was established by the authorized conditional submission, not a separate test job. The worker reports **two 15,360 MiB T4s**, driver 580.178.04; one model card was visible while both allocated cards were counted.

Fisher-R1 reported no current/planned GPU use or reservation. RLVR waited until **“Assess Issue 63 adjudication feasibility”** completed its existing PR #77 update and reached an idle investigator-review stop before launch. No Fisher-R1 work or shared frontend/status was changed. Included allowance was **91% five-hour /38% weekly** at initial refresh, **81%/36% immediately before launch**, and **40%/30% after release**, ordinary usage allowed. Limits are account-wide. After the investigator requested quieter monitoring, agent-driven provider polling and repeated narration were minimized; the independent **30-second monitor**, timeout, watchdog and budget clock were unchanged. No paid fallback, credit purchase, reset or top-up was requested.

| Identity | SHA-256 |
|---|---|
| Qualified and recovered executed runner | `fea1d359f709b089258ee1602b9b1dad6a1163c86dc508e8b7fd351192720f5e` |
| Corrected payload | `21f779c7541d8efa345119e7e8ca900ea88bf7df78381ff455a81ec06b5a416d` |
| Final wrapper, equal to published version-2 source | `e4f19b68cb9f44b2cfcb6825c52ac564d2482272cb86363713d95ad026bcbe77` |
| Verified runtime archive | `d3751604772259d1419065574843f3291d7c4b3bc879621de394789d1eeec8d9` |

[Published metadata](../experiments/qwen3_baseline_readiness/execution/issue78_run/receipts/published-metadata.json) confirms private mode, internet off, requested NvidiaTeslaT4 and exact Docker digest. Only admission/authorization/clocks were refreshed. [Recovered executed-source digests](../experiments/qwen3_baseline_readiness/execution/issue78_run/receipts/executed-source-sha256.json) match **28** returned small source/fixture/manifest files to preserved local bytes, including the runner, prompts, references, verifier and checkpoint manifest. The unchanged runner's checkpoint guard ran before model construction. Native rendered-prompt hashes and lengths **199–214** match the archived CPU verification. Returned packages are Torch **2.8.0**, Transformers **4.56.2**, NumPy **2.2.6**, SciPy **1.16.3**.

The [runner log](../experiments/qwen3_baseline_readiness/execution/issue78_run/receipts/remote/runner.log) still prints the model-default temperature/top-p fallback warning. In 4.56.2 this warning is emitted **before explicit generation kwargs are applied**. Unlike the historical nonconforming call, the recovered executed runner passes `temperature=1.0, top_p=1.0` explicitly. The actual-library merge qualification in PR #65 establishes their final precedence. This source/library chain mechanically verifies corrected effective settings; no direct hosted resolved-configuration dump was emitted, and none is claimed. See [conformance evidence](../experiments/qwen3_baseline_readiness/execution/issue78_run/receipts/conformance.json).

## Observed results and prospective stopping rule

[Raw results](../experiments/qwen3_baseline_readiness/execution/issue78_run/receipts/remote/probe-output/results.json) retain all returned texts, token IDs, stop reasons and qualified scores. [Reproduction](../experiments/qwen3_baseline_readiness/execution/issue78_run/receipts/reproduce_metrics.py) re-evaluates each response with the unchanged verifier/reference and agrees with every score; [derived metrics](../experiments/qwen3_baseline_readiness/execution/issue78_run/receipts/observed-metrics.json) preserve observed/planned denominators. All 16 outputs are whole-response JSON and end at native EOS. No in-flight group remained. The other **48 responses/12 groups were not sampled**, not fabricated failures.

| Prompt | D /4 | E /4 | F /4 | Reward vector |
|---|---:|---:|---:|---|
| d01 | 4 | 0 | 0 | 1,1,1,1 |
| d02 | 4 | 0 | 3 | 1,1,1,1 |
| d03 | 4 | 0 | 3 | 1,1,1,1 |
| d04 | 3 | 0 | 3 | 1,1,0,1 |

Qualified evidence-field counts (test/effect/SE/statistic/p) are **16/15/3/2/0**, each out of 16. J=0/16, U=15/16. Correct decisions do not establish correct supporting evidence. No sensitivity analysis, format repair or alternative credit was applied.

| Gate | Frozen requirement | Observed accounting | Outcome |
|---|---|---|---|
| F | ≥58/64 | 9/16; best possible 9+48=57/64 | **FAIL: impossible** |
| Truncations | ≤3/64 | 0/16 | Full-workload gate NOT ESTABLISHED |
| D | 13–57/64 | 15/16 | Full-workload gate NOT ESTABLISHED |
| E | 7–57/64 | 0/16 | Full-workload gate NOT ESTABLISHED |
| Mixed D groups | ≥4/16 | 1/4 | Full-workload gate NOT ESTABLISHED |
| Complete workload | 64 responses /16 groups | 16 /4 | NOT MET; authorized early failure |

After d03, F=6/12 could still reach exactly 58/64. After d04, maximum F fell to 57/64: the **first completed-group boundary** at which any gate became impossible. The runner stopped normally before a fifth call with `GATE_FAILED_STOPPED_NO_RESAMPLING`. Unlike the prior incomplete/nonconforming attempts, this is a valid prospective readiness failure under intended sampling despite partial workload completion. Conclude this frozen configuration; no training-feasibility continuation or automatic model search follows.

## Resource consumption and confirmed release

The conservative clock began **11:40:06.278 PST**; acceptance was **11:40:08.073**. Bootstrap began **12:05:52.368**, following about **25m46s** queue/setup wait, and ended **12:09:08.478**. Last results were persisted at **12:09:03.874**. First confirmed terminal **COMPLETE** was **12:09:16.537**, well before cooperative cutoff **12:28:06.278** or watchdog **12:35:06.278**. No cancellation was needed. Existing native timeout **3,000 s**, cooperative cutoff **submission+2,880 s**, watchdog **+3,300 s**, telemetry freshness/memory guards and all-card accounting stayed fixed; no allocation-based clock reset.

Bootstrap took **196.110 s**, including **72.885 s** restoring the unchanged runtime. Four generation/scoring groups took **20.385 s**, returning **1,127 tokens including EOS** (55.29 aggregate tokens/s); these short groups do not establish full-cap or training throughput. Sampled peaks were **8.040 /0 GiB**, with **98 samples per allocated card**; sampled telemetry is not an instantaneous peak certificate.

| Accounting quantity | Value |
|---|---:|
| Settled provider usage increment | **204.318 seconds** |
| Two-card conversion | **408.636 device-seconds =0.113510 device-GPU-hours** |
| Submission → first confirmed terminal | **1,750.259 seconds** |
| Conservative two-card bound including queue | **3,500.517 device-seconds =0.972366 device-GPU-hours** |
| Monitored target /overrun observed | **2 device-GPU-hours /No** |

The [monitor](../experiments/qwen3_baseline_readiness/execution/issue78_run/receipts/monitor.jsonl) exited normally on COMPLETE and zero reservation. [Initial](../experiments/qwen3_baseline_readiness/execution/issue78_run/receipts/release-audit-initial.json) and [settled follow-up release audits](../experiments/qwen3_baseline_readiness/execution/issue78_run/receipts/release-audit-final.json) agree: usage **13,522.881 provider seconds**, reservation **0**, paid scaling **false**. Physical allocation/release timestamps and an itemized device ledger are not exposed; retain both settled quota delta and conservative two-card submission-to-terminal accounting, which is not GPU busy time. [Resource accounting](../experiments/qwen3_baseline_readiness/execution/issue78_run/receipts/resource-accounting.json) and raw worker/telemetry receipts preserve the evidence.

Validation: **105 focused CPU tests pass**, alongside reproduced scoring, native completion/early-stop accounting, qualified source identity, receipt/resource arithmetic, lint and whitespace checks. Scientific/historical digest checks pass, and [the evidence manifest](../experiments/qwen3_baseline_readiness/execution/issue78_run/evidence-manifest.json) binds retained artifacts. No redundant preparation, new engineering, model/runtime download, alternative hardware/model, paid scaling, training or optimizer update occurred. Issue #78's one-shot authorization is consumed. Stop for investigator review after confirmed release; do not merge, retry or continue automatically.
