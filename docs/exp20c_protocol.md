# EXP-020C · Prepared bounded Kaggle GPU protocol

[Issue #31](https://github.com/mbzuaiciao/rl-reasoning-lab/issues/31) authorizes one
free Kaggle GPU pilot only after access/quota and necessary transfers are
approved. **Current endpoint: BLOCKED pending transfer approval and verification
of platform allocation-cap enforcement. No cloud execution has occurred.**
The entry point and private transfer manifest are prepared for review; this is
not a claim that a Kaggle notebook or GPU preflight ran.

## Evidence and preserved experimental identity

Read applicable local/ancestor AGENTS.md (none found; local Codex file empty),
the merged EXP-020 protocol, runtime freeze, runner, raw/replay artifacts and
report, and EXP-020B protocol, cache correction, raw smoke traces and report.
Preserve all scientific files and outcomes. EXP-020 remains INCONCLUSIVE at
19/192 responses and two complete mixed groups. EXP-020B remains BLOCKED after
proving actual CPU KV reuse but missing its runtime projection gate. No pooling.

Reuse exactly SmolLM3-3B revision
`a07cc9a04f16550a088caea529712d1d335b0ac1`, its tokenizer/template and the fixed
28 November 2026 template date. Verify all eight checkpoint files against the
original manifest. Keep the 24 development graphs (eight each at depths 2/4/6),
rendered prompts/token IDs, parser, binary complete-path reward, seed schedule,
ordering, batch size one and maximum 192 responses. Start from the beginning.
Only CUDA device and FP16 arithmetic are intentional numerical changes.

## Access, transfer and allocation admission

The authenticated existing Kaggle CLI reports 30.00 GPU hours remaining. It has
`kernels push --timeout`; local/official CLI source maps this to
`session_timeout_seconds`. These read-only facts are recorded in
`experiments/results/exp20c_access_preflight.json`. Quota is not proof that a
T4 can currently be allocated, that its memory is free, or that platform setup
is covered by a requested timeout. Refresh quota immediately before any launch.

No hash-verified, authorized Kaggle attachment for the exact checkpoint was
identified in owned dataset/model/notebook metadata. The complete local snapshot
is available. Approval is required to upload the eight cached checkpoint files
(6,167,528,915 bytes) plus the small deterministic source archive into the private
dataset `chingchao/exp20c-smollm3-a07cc9a`. Exact file paths, sizes and SHA-256
values, archive size and total bytes are in `transfer_manifest.json`. No upload,
dataset creation/version, new model download, notebook save or launch is included
in preparation. Never export `.kaggle` credentials, auth tokens or unrelated data.

The prepared metadata requests private execution, Internet disabled and
`NvidiaTeslaT4`. Kaggle labels that option T4 x2: compute must be restricted to
one visible T4 (`CUDA_VISIBLE_DEVICES=0`); the other must remain unused, with no
distributed processing. Record the actual physical inventory and visibility.
Reserve at least 90 minutes of quota conservatively for a possible two-device
45-minute allocation; this does not permit extending wall time.

A launch controller must first verify a platform-enforced session timeout no
longer than 2,400 seconds and that it covers GPU allocation/setup. Bound the
entire allocation, including platform setup, by an absolute deadline at most
2,700 seconds after the conservatively recorded submission/budget start. The
prepared entry rejects missing/expired cap evidence and refuses a launch with
less than 2,220 seconds remaining. A Python signal timer alone cannot guarantee
Kaggle deallocation or bound platform setup. **If platform enforcement cannot be
verified, do not launch, even after transfer approval.** This check is currently
unverified; no receipt or timing guarantee is fabricated.

The launch template deliberately contains false/pending admission fields. After
approval and verified attachment, a controller must render and freeze a fresh
receipt with actual quota, free-resource status, dataset verification, allocation
start/deadline, verified timeout and source-archive hash before submitting once.
A durable local launch-attempt record must be created exclusively before submit;
do not use a new notebook/version to bypass the one-attempt rule. The prepared
entry also creates an exclusive attempt record in Kaggle working storage. No
submitted script or allocation exists yet.

## Prepared runtime and pre-inference freeze

`experiments/exp20c_kaggle.py` is an offline thin entry point, not a launcher.
`launch.py` verifies/extracts only regular relative files from the reviewed source
archive, sets package paths and invokes it. The source whitelist excludes weights,
credentials and Git metadata. Source, protocol and fixture hashes are frozen
locally and committed before transfer; freeze the exact rendered submission too.

Require the existing Kaggle environment to provide Transformers 4.57.6 and a
CUDA-enabled Torch installation. Do not silently install/upgrade libraries. Use
local uv with the existing environment for preparation/tests; Kaggle uses its
preinstalled GPU environment. Record actual Python, package, CUDA and driver
versions, exact GPU/memory, numerical settings and limits in `runtime_freeze.json`
**before any forward call**. These values cannot be known from the local CPU
machine and remain unmeasured until authorized setup. If dependencies differ or
the GPU is not a T4, stop BLOCKED; no substitution or dependency download.

Use CUDA:0 FP16, SDPA, evaluation/inference mode, gradients disabled, four CPU
threads, one inter-operation thread, deterministic algorithms, TF32 disabled and
`CUBLAS_WORKSPACE_CONFIG=:4096:8`. No quantization, batching, serving framework,
training dependencies or optimizer. Validate initial free GPU memory against
6.15 GB of stored backbone tensors plus at least 2 GiB headroom; after model load
and each smoke call require at least 2 GiB free, and retain allocated/reserved
memory peaks. No GPU memory feasibility is claimed before these checks run.

The existing EXP-020B adapter forces `use_model_defaults=False, use_cache=True`
and validates full resolved generation settings. The CUDA adapter only moves
inputs/masks and synchronizes timings. Assert original rendered prompts match
before sampling. Preserve temperature 0.8, top-p 0.95, top-k 0, repetition penalty
1, one beam, original EOS/PAD/BOS, no grammar constraint and 256-token maximum.

## Bounded smoke, conditional production and return

One preflight phase, at most 300 seconds including verification/loading/setup,
runs at most three non-production object-list completions. Reuse EXP-020B's
233-token smoke prompt and forced lengths 8/64/256, with separate seeds
310001–310003. These are runtime probes, not graph rewards. CUDA-synchronized
hooks must demonstrate finite logits, full prefill then single-token forwards,
actual past-cache identity/growth in all 36 layers and stable cached-prefix
fingerprints. Preserve raw outputs/token IDs, traces, effective settings,
wall times and memory. Any failure, timeout, nonfinite values or inadequate
headroom stops BLOCKED. No sweep or retries.

Reuse EXP-020B's prespecified conservative projection unchanged: measured load
plus 60 seconds overhead plus 1.25 times `192 * max_prefill + 192 * 256 *
slowest_decode_cost`. Require at most 1,800 seconds. Report the shorter-workload
scenario as context only; it cannot relax the gate.

If preflight passes and the overall deadline leaves 1,800 seconds plus margin,
persist its receipt and run the original sampler once from the first graph/seed
under a new 1,800-second timer. Save raw rows incrementally with flush/fsync;
retain any active/interrupted slot. Do not resume, retry, tune, exclude, combine
with prior outputs or run further experiments. Incomplete production is
INCONCLUSIVE. For a complete run, GO requires all 24 groups, at least 8 mixed
groups, at least 4 in one band and at least 144/192 parseable completions;
otherwise NO-GO. Report original variance/advantages and diagnostic breakdowns.

Return `runtime_freeze.json`, smoke files, preflight receipt, `result.json`, raw
production journal and platform execution/resource logs from the exact saved
Kaggle version. Validate hashes, token/text/reward replay and summaries locally
without further inference before updating the report/frontend. Report actual
platform GPU allocation time separately from notebook process time and conservative
budget elapsed time. If outputs or platform timing cannot be retrieved, disclose
incompleteness; never claim a prepared script executed.

Stop at the final endpoint. Reused fixtures/seeds and device/dtype changes are
not independent replication or exact numerical equivalence. No inference result
establishes RL efficacy or training feasibility. No SFT, PPO, GRPO, Stage 2,
automatic subsequent issue or additional feasibility sweep is authorized.
