# EXP-020C · Private transfer and allocation preflight

[Issue #31](https://github.com/mbzuaiciao/rl-reasoning-lab/issues/31) · [Transfer approval](https://github.com/mbzuaiciao/rl-reasoning-lab/issues/31#issuecomment-7257935063) · [Frozen protocol](https://github.com/mbzuaiciao/rl-reasoning-lab/blob/main/docs/exp20c_protocol.md) · [Transfer receipt](https://github.com/mbzuaiciao/rl-reasoning-lab/blob/main/experiments/results/exp20c_transfer.json) · [Remote verification](https://github.com/mbzuaiciao/rl-reasoning-lab/blob/main/experiments/results/exp20c_transfer_verification.json) · [Runtime admission](https://github.com/mbzuaiciao/rl-reasoning-lab/blob/main/experiments/results/exp20c_runtime_admission.json)

**BLOCKED at allocation admission.** The approved private Kaggle transfer is
complete and its contents are verified. The total 45-minute GPU allocation cap
remains unverified, so **no notebook was submitted, no GPU was allocated and no
inference ran**. There is no GPU throughput result or GO/NO-GO reward decision.
The latest approval explicitly requires stopping here and proposing a practical
alternative for approval if existing platform controls cannot verify that cap.

## Measured access and transfer

| Check | Recorded state |
| --- | --- |
| Fresh GPU quota used / remaining / total | 0.00 h / **30.00 h** / 30.00 h |
| Local disk available before transfer | Approximately 85 GiB |
| Authorized dataset | `chingchao/exp20c-smollm3-a07cc9a`, version **1** |
| Requested and remotely observed visibility | **Private** |
| Approved files uploaded | **9**, exactly **6,167,586,609 bytes** of file payload |
| Existing checkpoint payload | 8 files, **6,167,528,915 bytes** |
| Frozen source archive payload | 1 file, **57,694 bytes** |
| Remote checkpoint verification | All eight file sizes and SHA-256 hashes match |
| Remote source verification | All 26 expanded member sizes and SHA-256 hashes match |
| Actual allocated GPU / VRAM / software image | Not measured |
| GPU smoke / production responses / training steps | **0 / 0 / 0** |

The existing authenticated Kaggle CLI/SDK 2.2.5 was used. No credentials, blob
tokens or signed upload/download URLs are included in evidence. The exact
checkpoint remains SmolLM3-3B revision
`a07cc9a04f16550a088caea529712d1d335b0ac1`; no alternate model or checkpoint was
selected. All local hashes were rechecked before upload. An installed SDK
no-resume bug stopped the first upload admission before any payload bytes were
sent; the normal SDK upload context then completed the approved transfer.
This was not an inference attempt or retry.

Kaggle accepted dataset creation, then its status/file-list endpoints temporarily
returned access errors during processing. Subsequent owned metadata confirmed the
new dataset is private and version 1. The checkpoint remains under `checkpoint/`.
Kaggle automatically expanded `source_bundle.tar.gz` into `source_bundle/`:
the resulting **34 regular files** are exactly the eight checkpoint files and
26 original archive members, with no extra content. Every remote file was read
back and hashed against the approved checkpoint manifest or original archive
member. Logical expanded bytes differ from compressed upload bytes; transport
and compression overhead were not measured. Read-back verification downloaded
only the already approved contents and used no GPU.

The original archive SHA-256 remains
`47c84b3617de4f4c466174f347ed338b341f0b684f6b243d250aad7dd04909cc`.
The approved archive, source/fixture/protocol freeze and original transfer
proposal are unchanged. Their earlier pending-approval fields are historical;
the linked approval and new receipts record authorization and completion.

## Allocation cap and practical alternative

The CLI supports `kernels push --timeout`; installed source maps it to
`session_timeout_seconds`. The SDK describes termination after the requested
session runtime. The [official CLI documentation](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md)
likewise describes a maximum run time. Neither establishes a bound for all
platform setup or GPU deallocation latency. No server launch acceptance or
actual allocation timing exists. **A 40-minute session timeout therefore has
not been treated as a verified 45-minute total allocation guarantee.**

The frozen admission requirement remains in force. Quota does not prove current
T4 availability or memory headroom, and those checks cannot be measured locally.
No session was allocated to bypass the cap gate. Actual Torch/Transformers/CUDA
versions, GPU memory, model loading, finite logits, KV-cache reuse and throughput
remain unmeasured. No unsupported compatibility or runtime claim is made.

The simple alternative awaiting **explicit approval** is one attended attempt
using Kaggle's existing **2,400-second session timeout**, with manual session stop
by **2,700 seconds from submission**, accepting that setup/deallocation overhead
cannot be strictly guaranteed within that window. No monitoring infrastructure
was built. This alternative has **not** been applied: the launcher and admission
receipt remain disabled. It would require an explicit resource-policy addendum
before launch; it does not change the science or permit another attempt.

## Minimal implementation and unchanged experiment

The sole bootstrap adjustment supports Kaggle's observed archive expansion. It
accepts the original archive by its SHA-256, or the expanded tree only after
checking the trusted source-manifest hash, exact inventory and every source hash
before imports. Extra files, symlinks and modified content are rejected. No
new source bundle, dataset version or extra upload was needed. The expanded
source is used read-only; experimental outputs would go to Kaggle working storage.

The scientific entry point and all 25 frozen source/fixture/protocol files are
unchanged from preparation commit `e824877`. The original 24 graphs, eight
samples per graph, rendered prompts/token IDs, parser, binary complete-path
reward, seeds, ordering, stochastic settings, 256-token maximum and gate remain
fixed. Only the intended T4/FP16 runtime differs from earlier CPU experiments.
The original sampler/scorer and EXP-020B's effective-cache checks are reused.

After a separately approved cap alternative or verified cap, a fresh exact
submission and runtime identity must be frozen before any inference. The same
preflight permits at most three non-production probes in **300 seconds**,
including loading/setup, with finite logits, memory headroom, demonstrated
incremental KV reuse and the conservative full-cap projection at most
**1,800 seconds**. Failure stops BLOCKED. Production remains one pass with
its own **1,800-second wall limit**, incremental raw saving and no retry,
resume, tuning or optimization sweep. No session has consumed that attempt.

## Reward gate remains unevaluated

| Development band | Complete groups / planned | Mixed groups | Variance, success and parseability |
| --- | --- | --- | --- |
| Depth 2 | 0/8 | Not measured | Not measured |
| Depth 4 | 0/8 | Not measured | Not measured |
| Depth 6 | 0/8 | Not measured | Not measured |

No GPU smoke or production data exists. The unchanged GO gate requires all
24 complete groups, at least 8 mixed, at least 4 mixed in one band, and at least
144/192 parseable responses. Incomplete production would be INCONCLUSIVE;
a complete pass would yield GO or NO-GO. No per-group rewards, advantages,
variance, token stops or GPU runtimes are fabricated from preparation.

EXP-020 remains **INCONCLUSIVE** at 19 responses and two complete mixed groups;
EXP-020B remains **BLOCKED** after CPU cache validation. Both outcomes and all
scientific artifacts are preserved, with no pooling. Reused fixtures/seeds and
device/dtype differences do not establish independent replication or exact
numerical equivalence. No inference result would by itself show RL efficacy or
training feasibility. **No training or Stage 2 was initiated.**

## Verification and stopping point

Validation passed: **208 Python tests**, Ruff checks and formatting, **11 frontend
tests**, Astro checking with zero errors/warnings/hints, and the **27-page
frontend build**. Desktop (1440 px) and mobile (390 px) light/dark inspection
confirmed readable layouts without page overflow. Remote evidence records
private visibility, exact contents and round-trip hashes; local admission tests
cover refusal to launch without cap evidence. Actual CUDA execution and Kaggle
allocation-cap enforcement were not tested. The source archive still passes
its isolated import/frozen-file audit. Final deliverable hashes are recorded
in `experiments/exp20c/artifacts.sha256`.

Stop pending the cap decision specified by the approval comment. No additional
model transfer, GPU attempt, monitoring infrastructure, paid resource, SFT,
PPO, GRPO, further sweep or Stage 2 is authorized by this report.
