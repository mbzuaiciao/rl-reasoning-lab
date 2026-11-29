# EXP-020C · Prepared Kaggle GPU feasibility pilot

[Issue #31](https://github.com/mbzuaiciao/rl-reasoning-lab/issues/31) · [Prepared protocol](https://github.com/mbzuaiciao/rl-reasoning-lab/blob/main/docs/exp20c_protocol.md) · [Access preflight](https://github.com/mbzuaiciao/rl-reasoning-lab/blob/main/experiments/results/exp20c_access_preflight.json) · [Exact transfer manifest](https://github.com/mbzuaiciao/rl-reasoning-lab/blob/main/experiments/exp20c/transfer_manifest.json)

**BLOCKED pending transfer approval and allocation-cap verification.** The Kaggle
implementation and source package are prepared, but **no notebook was submitted,
no GPU was allocated, and no inference ran**. This is an access-preflight
endpoint, not a GPU performance result or a GO/NO-GO reward decision.

## Actual access and checkpoint checks

The existing authenticated Kaggle CLI 2.2.5 returned the following read-only
quota snapshot at `2026-11-29T03:21:35.453362+00:00`. No credentials were printed or copied.

| Check | Observed state |
| --- | --- |
| GPU quota used / remaining / total | 0.00 h / **30.00 h** / 30.00 h |
| Exact local checkpoint | Verified, all eight pinned files |
| Local checkpoint bytes | **6,167,528,915** |
| Authorized, hash-verified Kaggle checkpoint attachment | Not identified |
| Actual allocated GPU / VRAM / software image | Not measured |
| GPU cache, finite-logit, memory and throughput preflight | Not run |
| Platform coverage of the total allocation cap | Not verified |
| New uploads / downloads / GPU jobs / GPU allocation seconds | **0 / 0 / 0 / 0** |

The complete local snapshot is SmolLM3-3B revision
`a07cc9a04f16550a088caea529712d1d335b0ac1`. Both weight shards and six
configuration/tokenizer/template/index files match the original manifest's
SHA-256 hashes and sizes. No new checkpoint download is needed locally.
Owned metadata checks found no SmolLM dataset, model or notebook match. Eight
owned dataset metadata rows were also inspected without finding a verified
matching attachment. This is a scoped metadata inventory, not proof that no
copy exists anywhere on Kaggle; unrelated private dataset contents were not read
or included in committed evidence.

Quota availability does not prove current T4 availability or free memory. Those
must be checked in the authorized environment before inference, with no fallback
to another model, GPU, dtype or paid service.

## Exact transfer awaiting approval

Issue #31 explicitly requires approval for a necessary new transfer. The
reviewable proposal is a new **private** Kaggle dataset:
`chingchao/exp20c-smollm3-a07cc9a`.

| Proposed file group | Files | Bytes |
| --- | --- | --- |
| Existing checkpoint, under `checkpoint/` | 8 | 6,167,528,915 |
| Deterministic `source_bundle.tar.gz` | 1 | 57,694 |
| **Total proposed dataset transfer** | **9** | **6,167,586,609** |

The source archive SHA-256 is
`47c84b3617de4f4c466174f347ed338b341f0b684f6b243d250aad7dd04909cc`.
It contains 26 regular files, including sources, fixtures, protocol and the source hash manifest,
with no model weights, credentials, `.kaggle` files, Git metadata or unrelated
account data. The separate checkpoint files are enumerated by exact name, size
and SHA-256 in the transfer manifest. No dataset has been created or updated.
Prepared private script metadata and `launch.py` would also need to be submitted
after admission is satisfied; the script currently refuses to run.

## Allocation cap is a separate prerequisite

The installed CLI supports `kernels push --timeout`, and its source maps that
option to `session_timeout_seconds`. The
[official CLI documentation](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md)
describes a maximum run time. That alone does not establish whether all platform
setup and GPU allocation are covered. No launch request or server acceptance
receipt exists yet, so no 45-minute allocation guarantee is claimed.

The prepared policy requires a verified platform session timeout of at most
2,400 seconds, plus a conservative absolute 2,700-second allocation deadline
starting no later than submission. If coverage cannot be established, stop even
after transfer approval. Python phase timers are additional guards; they cannot
force Kaggle to deallocate a session or bound pre-script platform setup. The
pending admission flags are false, and both the launcher and entry point fail
closed before CUDA initialization/model loading when evidence is missing.

The T4 option is labeled T4 x2 by Kaggle. The proposal permits compute on only
`cuda:0`, keeps the other device unused, and conservatively requires 90 minutes
of remaining quota for a possible two-device 45-minute allocation. It does not
permit distributed inference or a longer session. Physical inventory, device
visibility and actual platform allocation time must be reported if execution
later becomes authorized and possible.

## Prepared implementation and remaining checks

The thin entry point reuses the original sampler/scorer, exact 24 graphs,
rendered prompts/token IDs, seed order, binary reward and original gate. It
reuses EXP-020B's explicit effective-cache adapter and cache/projection checks.
The intended changes are one T4 and FP16. There are no serving frameworks,
quantization, batching changes, optimizers or training dependencies.

Source/fixture/protocol identity was committed in `e824877` before packaging.
After approved transfer and cap confirmation, the exact rendered submission must
also be frozen. Kaggle must provide Transformers 4.57.6 and CUDA Torch already;
actual Python, package, CUDA/driver, GPU and numerical settings will be persisted
before any forward call. Local uv preparation uses Python 3.13.12 and the existing
CPU environment; it does not establish Kaggle software compatibility.

The prepared preflight checks memory before/after loading, at least 2 GiB
headroom, finite logits, actual incremental KV reuse in all 36 layers, and a
conservative projection. At most three separate non-production probes (8/64/256
tokens, seeds 310001–310003) fit within one 300-second phase including setup/load.
Projection must fit 1,800 seconds. Only then may the original 192-response pass
run once under its own 1,800-second cap and the overall deadline. Raw rows are
saved incrementally with no retries, resumes, tuning or pooling.

| EXP-020C development band | Complete groups / planned | Mixed groups | Reward variance, success and parseability |
| --- | --- | --- | --- |
| Depth 2 | 0/8 | Not measured | Not measured |
| Depth 4 | 0/8 | Not measured | Not measured |
| Depth 6 | 0/8 | Not measured | Not measured |

No GPU smoke or production data exists. The gate—24 complete groups, at least
8 mixed, at least 4 in one band, and at least 144/192 parseable—is unevaluated.
Prior EXP-020 remains INCONCLUSIVE (19 responses, two mixed complete groups);
EXP-020B remains BLOCKED after CPU cache validation. Their files/results are
unchanged. Device/dtype differences and reused fixtures/seeds prevent treating a
future run as independent replication or exact numerical equivalence.

## Verification and stopping point

Local tests cover admission/time/quota gates, the disabled launch template,
source extraction and exact archive/checkpoint manifests, plus preservation of
prior outcomes. The actual CUDA path and Kaggle allocation-cap enforcement have
not been tested. No inference efficacy, training feasibility or RL improvement
claim follows from preparation. Stop pending the exact transfer approval and
verified cap; no SFT, PPO, GRPO, further sweep or Stage 2 was initiated.

Validation passed: **203 Python tests**, Ruff checks, **11 frontend tests**,
Astro type checking (zero errors, warnings or hints), and the **27-page frontend
build**. Desktop (1440 px) and mobile (390 px) inspection confirmed readable
light/dark layouts without page overflow. The isolated extracted source archive
imports and verifies all 25 frozen source files successfully; see
[package audit](https://github.com/mbzuaiciao/rl-reasoning-lab/blob/main/experiments/results/exp20c_package_audit.json).
Final deliverable and reused scientific-file hashes are recorded in
`experiments/exp20c/artifacts.sha256`. The prepared code is not evidence of GPU execution.
