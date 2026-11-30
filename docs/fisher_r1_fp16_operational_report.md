# Fisher-R1 FP16 operational feasibility results

2026-11-29 (America/Los_Angeles). **GO for the demonstrated operational path and the observed-workload resource projection, subject to review before any scored run.** Both pinned models completed four separate unscored development trajectories on Kaggle T4 x2. All eight terminal reports parsed. No scored task, training, quantization or paid allocation occurred. This is an AI-assisted operational investigation, not human statistical approval or evidence of benchmark reasoning performance.

The eight-trajectory authorization is exhausted. Execution stopped normally before the investigator's pause; resumption performed evidence analysis and reporting only. Human statistical review remains pending before scored inference, and this PR does not authorize a scored run.

## Authorization and unchanged scientific artifacts

The investigator explicitly approved identical FP16 conditions and standard vLLM two-stage pipeline parallelism after [PR #39](https://github.com/mbzuaiciao/rl-reasoning-lab/pull/39). [Authorization v1.2.0](../experiments/fisher_r1_feasibility/authorization.json) records that minimum exception to the original BF16/single-device proposal. It preserves the earlier investigator-signoff/adjudication arrangement, review pending status, model revisions, scientific criteria, sampling and trajectory limits, isolation requirements and resource ceilings. Original freeze flags are historical records and were not overwritten.

| Model | Exact revision |
|---|---|
| `Qwen/Qwen2.5-Coder-7B-Instruct` | `c03e6d358207e414f1eca0bb1891e29f1db0e242` |
| `May2222/Fisher-R1-7B` | `9da72c15ac1420737e6d1283d99a3b76138f7dc5` |

Both checkpoints were staged privately on CPU, their revisions resolved upstream, tensor files hashed and all 7,615,616,512 parameter values per model checked for source/FP16-cast finiteness. Original BF16 files were retained. There were **zero non-finite source or cast values**; maximum absolute source value was 442. Cast-to-zero counts were Fisher 4,042,063 (0.05308%) and Qwen 8,453,657 (0.11100%). These are precision diagnostics, not proof of behavioral equivalence. CPU casts do not inspect every GPU activation or establish GPU/CPU subnormal equivalence.

The [original bank freeze](../experiments/fisher_r1/bank_v1/freeze.json) remains `9f54bf7e8bf3fa8c0819dab279652df92dc761284092fcfcb8966e01b3d4eb76`; [v2 freeze](../experiments/fisher_r1_contract_v2/freeze.json) remains `11b9a3a6778167a7d1617fa2862967a26325d3c97ccd537cbc0e402ec9f7676c`. All 96 inputs, canonical references, scoring rules and human-review placeholders are unchanged. Existing integrity verification passed during preflight. No numerical re-audit was conducted. The prior [BF16 preflight finding](fisher_r1_feasibility_report.md) remains valid under its earlier precision condition.

## Execution evidence

[Summary and calculations](../experiments/fisher_r1_feasibility/fp16/summary.json), [compact complete output/tool traces](../experiments/fisher_r1_feasibility/fp16/smoke/trajectory-records.json), [GPU samples](../experiments/fisher_r1_feasibility/fp16/smoke/gpu-memory.csv), [Qwen server log](../experiments/fisher_r1_feasibility/fp16/smoke/qwen-server.log), [Fisher server log](../experiments/fisher_r1_feasibility/fp16/smoke/fisher-server.log) and [terminal receipt](../experiments/fisher_r1_feasibility/fp16/smoke/terminal.json) retain the measured evidence. The unmodified receipt with every rendered prompt remains in the [private Kaggle output](https://www.kaggle.com/code/chingchao/fisher-r1-fp16-unscored-smoke) as `smoke-receipt.json`, SHA-256 `8c7fc4895cc058b0d484f818bf45620be0e05abb1ecb42a324af44f78f8f444e`, and locally in the worktree. The review copy removes only redundant prompt bodies; prompt hashes, token counts, all assistant output, R code/stdout and parsing results remain.

| Runtime gate | Observed result / scope |
|---|---|
| Hardware | Two Tesla T4s, capability 7.5, driver 580.178.04; 15,636,037,632 CUDA-visible bytes per card (14.5625 GiB); approximately 14.46 GiB free after initial context creation. PCIe PHB connection, no NVLink. |
| Supported backend | Official vLLM **0.26.0**, PyTorch **2.11.0+cu130**, Transformers **5.20.2**, Ray **2.60.0**, Triton **3.6.0**, OpenAI client **2.54.0**. GPU image digest is retained in the terminal receipt. Standard Ray-backed PP=2, TP=1; no custom distributed code. |
| Precision / capacity | Both server logs confirm `torch.float16`, quantization=None, KV dtype auto (model FP16), max context 24,576, concurrency one, TRITON_ATTN, eager mode and chunked prefill=1,024. vLLM memory utilization 0.85 for both. |
| Memory fit | Each pipeline worker reports about **7.15 GiB weights**, **5.07–5.08 GiB allocated KV cache**, **0.14–0.15 GiB profiled peak activation**, **0.01 GiB profiled non-Torch increment**, and no CUDA-graph allocation. Cache capacity: 189,920 tokens, exceeding the configured one-sequence 24,576-token requirement. These profiler components and NVML totals use different accounting scopes. |
| Sampled memory peak | GPU 0: **12,925 MiB (12.62 GiB)**; GPU 1: **12,945 MiB (12.64 GiB)**. 682 approximately one-second observations/card. This is a sampled peak, not an instantaneous allocator maximum. |
| Sequential residency | Qwen ran first by the frozen seed/order. Both GPUs reported zero model memory used after its teardown, before Fisher loaded; the same unload check passed after Fisher. No simultaneous residency of both checkpoints. |
| Native R / isolation | R **4.6.1**, including base `stats`, passed round-trips. In the offline run R executed as UID/GID 65534 with a sanitized environment; the read-only development CSV returned write access −1. Kaggle metadata verifies Internet disabled during model/R execution. Only the three reviewed private staging outputs were attached; no benchmark inputs, keys, references, repository checkout or unrelated data were mounted. |
| Interface / limits | Native tokenizers loaded from pinned local artifacts. Initial rendered prompt hashes and token counts matched for both models on all four problems. Temperature 0.3, top-p 0.9, recorded seeds, 10 turns, 2,048 new tokens/turn, 8,192 generated/trajectory, 24,576 context, 30-second R calls and 720-second trajectory limits were retained. No cap was reached. |
| Logging / cancellation | Full rendered prompts retained privately; public traces retain usage, timings, code, observations, errors, final reports and parsing. Exact smoke session **375975948** and its live Stop Session control were verified. Platform timeout 9,000 seconds and attended submission deadline 9,600 seconds bounded this job well inside the overall cap. Cancellation was available but not exercised: the job completed normally, with zero reserved GPU quota at terminal verification. |

Actual memory fit is established for this configuration, including backend KV reservation; the development prompts did not stress the maximum context. Largest prompt-plus-completion totals were 1,546 tokens for Qwen and 2,945 for Fisher. The cache-capacity diagnostic is not evidence of a generated 24,576-token stress trajectory, nor permission to run concurrent trajectories.

Package installation used official wheels. The preparation install log records conflicts with unused packages in the broad Kaggle image; the vLLM import/FP16 probe and complete offline run succeeded. No general claim of consistency for every Kaggle package is made, and no unrelated package environment was repaired.

## Eight unscored trajectories

The [separate public development inputs](../experiments/fisher_r1_feasibility/fp16/runtime-inputs/public/) cover paired continuous outcomes, matched binary outcomes, conditional linear association and tied ordinal association. They were generated deterministically with seed 260807440, outside the frozen bank. Same inputs/order were used for both models; sampling seeds and hashes were frozen before launch. No reference answers or benchmark scores were generated for these problems.

| Model | Trajectories / parsed | Generated / prefill tokens | Total trajectory wall | API output tokens/s | Model-requested R calls / errors |
|---|---:|---:|---:|---:|---:|
| Qwen | 4 / 4 | 1,921 / 8,236 | 116.97 s | 16.73 | 5 / 1 |
| Fisher | 4 / 4 | 4,784 / 27,529 | 289.40 s | 16.65 | 16 / 1 |

The output rates divide generated tokens by API-call wall time, including prefill and client latency; they are not isolated decode benchmarks. End-to-end trajectory rates were 16.42 and 16.53 output tokens/s respectively. Load/warmup took Qwen 147.13 seconds and Fisher 148.09 seconds. The main run took 1,011.01 seconds, including setup, integrity checks, installation, loading and unloading.

Qwen's binary task made an invalid R call (`x` was not a matrix and `y` was absent). Fisher's adjustment task requested unavailable package `car`. Later tool calls succeeded in each affected trajectory, and both final reports parsed. There were **19 successful calls out of 21**, totaling 0.255 seconds inside R execution; R startup/teardown and API time are accounted separately in trajectory wall time. These are observable tool errors, not independently adjudicated statistical-method failures. No model trajectory was rerun.

No OOM, backend API exception, non-finite probability failure or non-finite tool-output flag was observed. This bounded check does not prove stability for every input. Parsing success measures terminal format only: validity, requested-procedure compliance, numerical accuracy and conclusion correctness were not scored. Canonical Raw/Strict were not applied. More tokens or tool calls do not establish better reasoning.

## Resource accounting and the additional 192 trajectories

Three GPU jobs ran: environment probe, backend probe and the single eight-trajectory job. Each allocated the existing two-device configuration. Three further jobs used CPU only for checkpoint/dependency/input preparation. Both public checkpoints (about 30.49 GB including tokenizer/config files) and 0.835 GB of offline wheels remain in private Kaggle outputs; no tensor binaries were added to Git. Model execution used those read-only outputs offline.

| Accounting quantity | Result |
|---|---:|
| Conservative budget charge, both devices from submission through each terminal observation | **2,849.31 GPU-seconds = 0.7915 GPU-hours** |
| Remaining device allocation | **11.2085 GPU-hours** |
| Accounted inference-stage wall interval | **35.40 minutes** |
| Remaining accounted wall allowance | **15.4101 hours** |
| Paid allocation / spend | **$0 / $0** |
| Model-generated trajectories / tokens | **8 / 6,705** |
| Scored trajectories / training steps | **0 / 0** |

The provider's raw quota increase was 1,202.302 seconds. Its units are preserved separately rather than assumed to equal two-device consumption. Exact physical setup/deallocation timestamps were unavailable; charging both devices from submission to terminal observation intentionally includes queue/setup, load, idle and controller delay. All submitted jobs were terminal before the pause. No paused documentation interval or resumed reporting was charged as active inference time.

The measured means were Qwen 29.2428 seconds/trajectory and Fisher 72.3511. Fixed overhead from the main job was `1,011.0105 − 116.9713 − 289.4045 = 604.6347 seconds`, including both loads/unloads and the cold artifact/installation setup. For **192 additional** trajectories (96/model):

```text
base wall = 604.6347 + 96 × 29.2428 + 96 × 72.3511 = 10,357.65 seconds
with 25% headroom = 3.5964 elapsed hours
both GPUs = 7.1928 additional GPU-hours
including already charged smoke/preflight = 7.9843 GPU-hours < 12
```

This fits the **remaining** 11.2085 GPU-hours and 15.4101 wall hours. Repeating each model's slowest observed development duration for all its tasks, plus the same fixed overhead and headroom, gives 8.9693 additional GPU-hours; this also fits, but is not a worst-case bound.

**Important budget sensitivity:** the earlier protocol's unmeasured planning range was 2,000–4,000 output tokens/trajectory. Using the now-observed API output rates, those scenarios require approximately **16.40–32.38 additional GPU-hours with headroom**, exceeding the remaining allocation. Under that planning assumption the recommendation is **REVISE**, not GO or a resource expansion. The empirical projection above replaces assumed lengths with this smoke's short outputs (480/model-trajectory for Qwen, 1,196 for Fisher); four development problems/model do not establish the scored-bank length distribution. Longer histories, extra R turns or longer responses could exhaust the cap. No completion guarantee or population interval follows from this sample.

Projected paid cost remains **$0 only if free quota and the same suitable environment are available**; no paid allocation is authorized. The $50 nominal ceiling remains a ceiling, not spending permission. Preserve the hard 12 device-GPU-hour/16 wall-hour caps, 25% projection headroom, OOM/reference-exposure/cancellation/accounting stops and missingness rules. If a revised workload projection exceeds the remaining budget, report REVISE and stop; never expand resources or infer a model advantage from an incomplete unmatched bank.

## Disposition and remaining requirements

**The approved FP16 operational test is complete.** The observed-workload projection supports conditional operational GO; retaining the original 2,000–4,000-token planning envelope requires REVISE. Reviewers must evaluate that workload assumption before any full-bank authorization. No further smoke or scored inference is authorized by this report.

Before scored inference, human statistical review and the investigator's dated signoff under the agreed arrangement remain required, along with separate explicit scored-run authorization. FP16 may affect the checkpoints differently, and the historical Qwen initialization revision remains uncertain as accepted. No inference about transfer, specialization, causal RL effects or attenuation is made from these eight outputs. All scientific interpretation limits in contract v2 remain in force.

Source base: main `812f2909355684bf93c503883b4cec5a32e24bf4`. No applicable `AGENTS.md` was found in the checkout or its applicable parents. Existing experiments and conclusions were preserved. The [operational evidence manifest](../experiments/fisher_r1_feasibility/fp16/freeze.json) pins this report, authorization, sources and retained review artifacts separately from the unchanged original bank/v2 freezes. The CPU-only [summarizer](../experiments/fisher_r1_feasibility/fp16/summarize.py) recomputes metrics from saved receipts; it submits no jobs and downloads nothing. No model or GPU execution was repeated after resumption.
