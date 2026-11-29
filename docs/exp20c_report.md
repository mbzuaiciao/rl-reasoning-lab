# EXP-020C · Retry blocked before model loading

[Issue #31](https://github.com/mbzuaiciao/rl-reasoning-lab/issues/31) · [Approved retry addendum](https://github.com/mbzuaiciao/rl-reasoning-lab/blob/main/docs/exp20c_retry_addendum.md) · [Retry freeze](https://github.com/mbzuaiciao/rl-reasoning-lab/blob/main/experiments/exp20c/retry_submission/submission_freeze.json) · [Retry audit](https://github.com/mbzuaiciao/rl-reasoning-lab/blob/main/experiments/results/exp20c_retry_audit.json) · [Raw platform log](https://github.com/mbzuaiciao/rl-reasoning-lab/blob/main/experiments/results/exp20c_retry_platform.log)

**BLOCKED.** The one explicitly approved retry started within the startup window,
then **version 2 terminated with ERROR during bootstrap**, before loading the
experimental code or model. Chrome reports failure after **7.8 seconds**. The
exact SDK quota delta is **7.82 GPU-seconds consumed, with 0 reserved afterward**.
No smoke or production response exists. The reward gate and GPU runtime
feasibility remain unevaluated. There is no further retry, training or Stage 2.

The bootstrap could not find the frozen source manifest at its expected mounted
path. This is a packaging/access failure, not a measurement of inference
performance or reward quality. No fallback, runtime repair or additional job was
attempted after the failure.

## Cancellation access and exact retry identity

Before submitting, Chrome access through `com.google.Chrome` succeeded. The
existing EXP-020C page and Active Events panel showed version 1 canceled and
zero active events. The cancellation route had already been proven: match the
EXP-020C version card, open More options, then Stop Session. The run ID is visible
in that notebook's Edit link without opening the editor; it can also be supplied
to the existing SDK cancellation endpoint. No unrelated tab/account was opened.
The [access receipt](https://github.com/mbzuaiciao/rl-reasoning-lab/blob/main/experiments/results/exp20c_retry_access.json)
records this check, the canceled prior version and 108,000 free GPU quota seconds.

Commit `a59ef53` froze the retry addendum, exact rendered script/metadata,
admission receipt and verified scientific hashes before the one additional SDK
submission. The accepted version was **2**. Its source read-back matches the
frozen script SHA-256
`69a0b1561c83f62841e6052a5c9f9b186d886a6796c59050409dff425834651a`.
Chrome identified its exact run and showed it already running for 4.7 seconds.
The [identity receipt](https://github.com/mbzuaiciao/rl-reasoning-lab/blob/main/experiments/results/exp20c_retry_identity.json)
links that observed run to the SDK version/source; no ID was guessed.

| Retry control | Recorded state |
| --- | --- |
| Additional submissions / accepted version | **1 / 2** |
| Submitted | **29 November 2026, 10:42:12 a.m. Pacific** |
| Original startup window / deadline | **480 seconds / 10:50:12 a.m. Pacific** |
| Platform session timeout | **2,400 seconds** |
| Absolute manual-stop deadline | **11:27:12 a.m. Pacific** |
| Requested accelerator / Internet | **T4 (Kaggle labels T4 x2) / disabled** |
| Saved script / dataset privacy | **Private / private** |
| Checkpoint attachment | Existing dataset version 1, pinned SmolLM3-3B revision |
| Terminal before startup and manual-stop deadlines | **Yes / yes** |
| Manual cancellation required for version 2 | **No: already terminal ERROR** |

The frozen budget start precedes the actual submission call by less than one
millisecond, so its deadlines are conservative relative to submission. The
original admission still requires at least 2,220 seconds remaining: 300 seconds
for setup/smoke, 1,800 for production and a 120-second margin. A queued request
would have been canceled promptly at expiry. This retry instead terminated well
before that point. The 40-minute runtime timeout was requested but its enforcement
was not tested by this short failed run.

## Bootstrap failure and measured consumption

The raw platform log records FileNotFoundError at **1.238529 seconds** on the
platform log clock. The expected file was:

`/kaggle/input/exp20c-smollm3-a07cc9a/source_bundle/experiments/exp20c/source_freeze.json`

Failure occurred in `prepare_sources`, before `runpy.run_path` could import the
experimental runner. Thus checkpoint loading, CUDA memory inspection, effective
configuration checks, finite-logit/cache probes and projection were never
reached. The actual mounted source root was not established; the log does not
show that the verified remote files were corrupt or absent from the dataset.
No new job was launched to investigate or repair the assumption.

| Measurement | Recorded result |
| --- | --- |
| Final SDK session status | **ERROR** |
| Chrome confirmation | **Version 2 failed to run after 7.8s** |
| Submission to first terminal observation | **41.635 seconds** |
| GPU quota used before / after | **0 / 7.82 GPU-seconds** |
| Retry GPU quota consumption | **7.82 GPU-seconds** |
| GPU quota reserved afterward | **0 GPU-seconds** |
| Returned working files / raw platform log | **0 files / 2,500 bytes** |
| Model loads / forward calls / smoke / production responses | **0 / 0 / 0 / 0** |
| Training steps | **0** |

These GPU figures come from the exact SDK accelerator-quota used-time delta,
not rounded CLI hours, inferred model timing, or multiplication by the requested
T4 x2 count. The 7.8-second browser duration includes platform processing such as
error-page conversion; it is not inference throughput. GPU hardware inventory,
VRAM, CUDA/package versions, model compatibility, loading and sampling performance
were not measured. The bootstrap traceback exposes Python 3.13 paths, but does
not establish the complete runtime identity.

The [terminal receipt](https://github.com/mbzuaiciao/rl-reasoning-lab/blob/main/experiments/results/exp20c_retry_terminal.json)
and [status observations](https://github.com/mbzuaiciao/rl-reasoning-lab/blob/main/experiments/results/exp20c_retry_status.json)
record ERROR and zero reserved quota. Chrome independently confirmed version 2's
terminal failure. No Stop Session action was needed once terminal state was
verified. No new version, restart or additional retry followed the failure.

## Preserved first attempt and scientific identity

The earlier version 1 result and its artifacts are unchanged. It remained queued,
then was canceled with **0 GPU-seconds consumed**. Its 45-minute manual-stop
deadline was missed: cancellation was verified about 124.42 minutes after
submission while browser-access requests delayed the stop. Cancellation access
should have been verified before that submission. The compliant retry timing
does not erase that earlier deviation. See its [execution audit](https://github.com/mbzuaiciao/rl-reasoning-lab/blob/main/experiments/results/exp20c_execution.json),
[stop receipt](https://github.com/mbzuaiciao/rl-reasoning-lab/blob/main/experiments/results/exp20c_stop_receipt.json)
and [original report snapshot](https://github.com/mbzuaiciao/rl-reasoning-lab/blob/96dfe74/docs/exp20c_report.md).

| Submission | Final platform status | GPU quota consumed | Inference | Timing compliance |
| --- | --- | --- | --- | --- |
| Version 1 | CANCEL_ACKNOWLEDGED | 0 GPU-seconds | None | Manual stop late |
| Explicitly approved retry, version 2 | ERROR | 7.82 GPU-seconds | None | Terminal within both deadlines |

The approved private transfer remains verified: **6,167,586,609 payload bytes**,
eight checkpoint files and the 57,694-byte source archive. All eight remote
checkpoint and 26 source-member hashes passed read-back verification. Dataset
version 1 remains private; its 34-file API inventory was rechecked before retry.
No source/checkpoint was transferred again and no dataset version was added.
The [transfer evidence](https://github.com/mbzuaiciao/rl-reasoning-lab/blob/main/experiments/results/exp20c_transfer_verification.json)
is preserved. The failed worker lookup does not invalidate those remote checks.

All **25 frozen scientific source/fixture/protocol files** and the approved source
archive remain unchanged. The same 24 graphs, eight samples each, rendered
prompts/token IDs, parser, binary complete-path reward, seeds, ordering,
256-token maximum and original gate were retained. The intended runtime remains
single-device T4 FP16 with effective caching. The existing bootstrap was reused;
only the new receipt's dates/attempt identity changed.

The same maximum three probes in 300 seconds must prove finite logits, memory
headroom, incremental KV reuse and a conservative projection ≤1,800 seconds.
Only PASS permits one production run under its **1,800-second wall limit**, with
incremental raw saving and no resume/tuning. No smoke or production phase ran in
either Kaggle submission; none of these criteria was relaxed to obtain a result.

## Reward gate and final stopping point

| Development band | Complete groups / planned | Mixed groups | Variance, success and parseability |
| --- | --- | --- | --- |
| Depth 2 | 0/8 | Not measured | Not measured |
| Depth 4 | 0/8 | Not measured | Not measured |
| Depth 6 | 0/8 | Not measured | Not measured |

GO still requires all 24 complete groups, at least 8 mixed, at least 4 mixed in
one band and at least 144/192 parseable responses. BLOCKED is a preflight endpoint;
it is not NO-GO or an incomplete production result. No reward, advantage,
variance, token-stop or throughput data is fabricated from these failures.

EXP-020 remains INCONCLUSIVE at 19 responses and two complete mixed groups;
EXP-020B remains BLOCKED after CPU cache validation. No prior output is pooled
or rescored into a different outcome. These attempts do not establish RL efficacy,
training feasibility, independent replication or the absence of a reward signal.
The explicitly approved retry is exhausted. **No additional retry, training or
Stage 2 is initiated.**

## Verified CPU mount and local bootstrap fix

The separate [private CPU-only check](https://www.kaggle.com/code/chingchao/exp-020c-cpu-source-path-check)
found the 2,855-byte source manifest at:

`/kaggle/input/datasets/chingchao/exp20c-smollm3-a07cc9a/source_bundle/experiments/exp20c/source_freeze.json`

Its SHA-256 matches the frozen checksum:
`6fc8e21e4d4f4b571feef8edb4144bbfeba05de550d5b22be8160d6dfc15d160`.
The [CPU result](https://github.com/mbzuaiciao/rl-reasoning-lab/blob/main/experiments/results/exp20c_cpu_path_check.json)
is preserved. The prospective bootstrap now uses that verified dataset mount.
A local regression test reconstructs the same layout from the unchanged source
archive, checks the path passed by `main()`, validates the pinned manifest checksum
and stops before runner/model imports. This fix submits no Kaggle job. Both prior
attempts, their frozen submissions and their recorded outcomes remain unchanged.

## Validation

All **210 Python tests** passed, including 22 focused EXP-020C tests. Ruff checks
passed. The frozen scientific files, retry submission identity, preserved prior
results and failure-log audit passed. All **11 frontend tests** passed; Astro
checking reported zero errors, warnings or hints, and the **27-page build**
succeeded. Desktop (1440 px) and mobile (390 px) light/dark inspection confirmed
readable layouts without page overflow. Final deliverable hashes are recorded
in `experiments/exp20c/artifacts.sha256`. The report uses the existing
Apple-inspired Astro layout.
