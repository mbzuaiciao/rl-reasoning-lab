# EXP-020C · Queued and canceled Kaggle attempt

[Issue #31](https://github.com/mbzuaiciao/rl-reasoning-lab/issues/31) · [Attended-policy addendum](https://github.com/mbzuaiciao/rl-reasoning-lab/blob/main/docs/exp20c_attended_addendum.md) · [Exact submission freeze](https://github.com/mbzuaiciao/rl-reasoning-lab/blob/main/experiments/exp20c/submission/submission_freeze.json) · [Execution audit](https://github.com/mbzuaiciao/rl-reasoning-lab/blob/main/experiments/results/exp20c_execution.json) · [Stop verification](https://github.com/mbzuaiciao/rl-reasoning-lab/blob/main/experiments/results/exp20c_stop_receipt.json)

**BLOCKED.** One private T4 submission was accepted as version 1, stayed queued,
and was **successfully canceled without inference**. Kaggle's exact quota API
records **0 GPU-seconds consumed and 0 reserved afterward**. No smoke or
production response exists; the reward gate and GPU runtime feasibility remain
unevaluated. No retry, training or Stage 2 followed.

**The agreed 45-minute manual-stop deadline was missed.** Cancellation was
verified about **124.42 minutes after submission**, after browser-access delays.
The zero GPU consumption does not make the late cancellation compliant with the
agreed deadline. This is an execution-management limitation and a disclosed
protocol deviation, not a GPU performance or reward-signal result.

## Approved policy and frozen submission

The user explicitly approved one attended attempt using Kaggle's existing
**2,400-second session timeout** and manual stop by **2,700 seconds from
submission**, accepting uncertainty in platform setup/deallocation overhead.
This superseded only the requirement to prove a strict total-allocation
bound. The receipt retains `allocation_cap_verified=False`; no guarantee was
fabricated. All scientific criteria and smoke/production limits stayed fixed.

Commit `e84175a` froze the addendum, bootstrap, tests and exact rendered
submission before the single SDK call. The scientific entry point, approved
archive and all **25 frozen source/fixture/protocol files** are unchanged.
The bootstrap substitutes only the approved attended admission policy; loading,
smoke, projection, generation, journaling and scoring stay byte-identical.

| Submission check | Recorded state |
| --- | --- |
| SDK submissions / accepted version | **1 / 1** |
| Submission timestamp | `2026-11-29T16:25:00.088832+00:00` |
| Conservative budget start / manual-stop deadline | `16:24:28.545154 UTC` / `17:09:28.545154 UTC` |
| Requested and observed privacy | **Private** |
| Requested accelerator / Internet | **T4 (Kaggle labels T4 x2) / disabled** |
| Script read-back before and after cancellation | SHA-256 identical to frozen submission |
| Dataset | `chingchao/exp20c-smollm3-a07cc9a`, version 1 requested |
| Checkpoint | SmolLM3-3B revision `a07cc9a04f16550a088caea529712d1d335b0ac1` |

The saved script SHA-256 is
`0112f2f7d26d26de5493d30408c6a05847c452f1ddb142772dbdc1dd402efa5d`.
The saved version's metadata confirms private execution, GPU enabled, T4 and
Internet off. These are submission settings, not measurements of allocated
hardware. See the [submission receipt](https://github.com/mbzuaiciao/rl-reasoning-lab/blob/main/experiments/results/exp20c_submission_attempt.json)
and [remote source verification](https://github.com/mbzuaiciao/rl-reasoning-lab/blob/main/experiments/results/exp20c_remote_submission.json).

## Queue, cancellation and actual consumption

| Measure | Recorded result |
| --- | --- |
| Terminal SDK status | **CANCEL_ACKNOWLEDGED** |
| Browser confirmation | **Version 1 was canceled** |
| Stop verification time | `2026-11-29T18:29:25.194146+00:00` |
| Submission to stop verification | **7,465.105 seconds (124.42 minutes)** |
| Manual-stop deadline met | **No** |
| GPU quota used before / after | **0 / 0 GPU-seconds** |
| GPU quota reserved after stop | **0 GPU-seconds** |
| Recorded GPU quota consumption | **0 GPU-seconds** |
| Worker allocation / hardware runtime / compatibility | Not observed / not measured / not verified |
| Model loads / smoke / production generations | **0 / 0 / 0** |
| Returned files / platform log / browser output | **0 files / empty / 0 B** |
| Training steps | **0** |

Consumption uses the exact SDK accelerator-quota used-time delta from
[before submission](https://github.com/mbzuaiciao/rl-reasoning-lab/blob/main/experiments/results/exp20c_quota_before.json)
to the cancellation receipt, rather than rounded CLI hours or an inferred
process duration. The session was observed queued before cancellation, with
zero used/reserved time. No hardware timing, VRAM, installed package versions,
model loading, CUDA cache trace or throughput was measured. No execution output
exists to replay; the local audit reuses the original empty-row diagnostics and
verifies source identity without model inference.

The frozen admission check requires at least **2,220 seconds** remaining for
300 seconds of setup/smoke, 1,800 seconds of production and a 120-second margin.
Its latest permissible admission time was **16:32:28.545154 UTC**. Kaggle was
still queued afterward. The expired receipt would reject a later start; none was observed.
The deadline, smoke requirements and sample count were not relaxed.

The public CLI has no stop command; SDK cancellation requires a session ID that
its submission/status responses do not expose. The
[upstream cancellation issue](https://github.com/Kaggle/kaggle-cli/issues/1169)
describes this API boundary. Direct authenticated lookup of this private
notebook's web metadata did not resolve it. Browser access was requested solely
for the stop control. The permission call remained pending and expired, followed
by another Chrome display-name access timeout; bundle-ID Chrome access then
succeeded after explicit approval. **A working cancellation path should have
been verified before submission.** The pending browser call prevented the
promised attended manual stop from being completed by its deadline.

Only this notebook's existing version was inspected in Chrome. Its Active Events
menu's **Stop Session** control canceled it; the Logs tab confirmed cancellation.
The SDK independently returned CANCEL_ACKNOWLEDGED, zero reserved GPU time, an
empty output list and an empty log. The script and version remain unchanged.
No session was launched/restarted during cancellation, and no notebook or account
setting was modified. The full queue interval is not a model execution runtime.
The requested 40-minute runtime timeout was not tested by an executing worker.

## Verified private transfer and unchanged science

The earlier approved private transfer remains verified: **6,167,586,609 payload
bytes** across eight checkpoint files and the 57,694-byte source archive.
Version 1 is private. All eight checkpoint and 26 source-member hashes passed
read-back verification. Kaggle expands the archive into `source_bundle/`, giving
exactly 34 remote files. The bootstrap verifies that exact tree and its trusted
manifest hash before imports. No second source/checkpoint transfer or dataset
version was created. The [transfer receipt](https://github.com/mbzuaiciao/rl-reasoning-lab/blob/main/experiments/results/exp20c_transfer.json)
and [hash verification](https://github.com/mbzuaiciao/rl-reasoning-lab/blob/main/experiments/results/exp20c_transfer_verification.json)
are preserved.

The same 24 graphs (eight each at depths 2/4/6), eight samples per graph,
rendered prompts/token IDs, parser, binary complete-path reward, seeds, order,
256-token maximum and gate were retained. The intended runtime remained
single-device T4 FP16 with effective caching. At most three smoke probes in
300 seconds must prove finite logits, memory headroom, incremental KV reuse and
a conservative full-cap projection at most 1,800 seconds. Production remains
one pass under its own **1,800-second wall limit**, with incremental raw saving
and no retry, resume, tuning or optimization sweep. None of those phases ran.

## Reward gate remains unevaluated

| Development band | Complete groups / planned | Mixed groups | Variance, success and parseability |
| --- | --- | --- | --- |
| Depth 2 | 0/8 | Not measured | Not measured |
| Depth 4 | 0/8 | Not measured | Not measured |
| Depth 6 | 0/8 | Not measured | Not measured |

The unchanged GO gate requires all 24 groups, at least 8 mixed, at least 4 mixed
in one band and at least 144/192 parseable responses. No production began;
BLOCKED is an access/admission endpoint, not a complete-run NO-GO or an incomplete
production result. No reward, advantage, variance, token-stop or throughput
measurements are fabricated.

EXP-020 stays **INCONCLUSIVE** at 19 responses and two complete mixed groups;
EXP-020B stays **BLOCKED** after CPU cache validation. Prior results and scientific
artifacts are preserved without pooling. Reused fixtures/seeds and device/dtype
differences do not establish independent replication or numerical equivalence.
This blocked allocation cannot establish RL efficacy, training feasibility or
the absence of a usable reward signal. Stop this feasibility attempt here;
there is no retry or automatic follow-up experiment.

## Validation and stopping point

All **209 Python tests** and Ruff checks pass, including 21 focused admission
and source-integrity tests. The submission freeze, unchanged scientific files,
remote script identity and empty-output audit passed. All **11 frontend tests** passed; Astro checking reported zero errors, warnings
or hints, and the **27-page build** succeeded. Desktop (1440 px) and mobile
(390 px) light/dark inspection confirmed readable layouts without page overflow.
Final deliverable hashes are in `experiments/exp20c/artifacts.sha256`. The existing
Apple-inspired Astro layout is preserved. No paid resources, training or Stage 2.
