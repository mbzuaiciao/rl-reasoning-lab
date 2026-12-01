# Fisher-R1 Issue #86: cancelled technical smoke, NO-GO

**NO-GO for scored-run readiness.** The single authorized smoke submission was cancelled by the operator watchdog after a monitoring startup/identity race, before any worker, R, model or trajectory evidence was returned. This is an operational failure, not a test failure of either checkpoint or the scientific protocol. No retry was submitted. The earlier allowance-related admission stop in PR #87 remains historical; the investigator explicitly superseded that gate and personally assumed Codex-credit/refill management. No refill or credit purchase was performed by this task.

Work remained in the dedicated Fisher-R1 worktree on `codex/fisher-r1-issue86-live-smoke`, from main `c9761a0`. No applicable `AGENTS.md` was found. The existing CPU qualification was not repeated. Read-only freeze verification passed for all 286 parent artifacts and five scorer-amendment artifacts. The frozen bank, prompt, scientific criteria/method, scorer v1.0.1, Phase I and previous NO-GO record are unchanged.

## Single-session evidence

| Item | Observed result |
|---|---|
| Pre-submission admission | Fresh quota: 108,000 provider quota seconds allowed, 13,522.881 used, zero reserved, paid scaling false. RLVR chat idle; authenticated Kaggle Active Events showed no running workload. Both reused Phase I checkpoint artifacts remained private at version 1. |
| Accepted submission | Private notebook `chingchao/fisher-r1-phase2-technical-smoke`, version 1, session **376865853**; submitted December 1, 2026, **21:15:17.705 UTC**. Exactly one push. Requested native timeout 4,800 seconds and `NvidiaTeslaT4`. |
| Published admission | API confirms private, Internet disabled, T4 machine shape and exact pinned container `gcr.io/kaggle-private-byod/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf`. Browser Active Events confirmed version 1 / T4 × 2 and supplied the session ID. No live NVML evidence was returned. |
| Payload isolation | Exactly 12 allowlisted files: existing PR #81 runtime components, minimal driver, common frozen prompt and the two fixed development fixtures. No scored bank, scientific keys, review files, final-bank seeds or repository checkout attached. Only the two Phase I checkpoint/offline-wheel artifacts were reused. |
| Published source identity | Submitted and published wrapper hashes agree: `a664dc967f9facf053f3dd48e48e357f1cced547b177e60a18a11d364d8b99b4`. This proves published bytes, not executed worker identity. |
| Returned evidence | Kaggle output retrieval returned only a log containing `[]`; no bootstrap/driver receipt, R probe, checkpoint load, memory trace or model response. **0/4 trajectories evidenced**; whether any worker initialization began is unverified. No missing trajectory is scored as a model/scientific failure. |

## Monitoring failure and release

Two authenticated local processes were in standby before submission: a 30-second status/quota monitor and a separate-process cancellation watchdog. The integration wrote `attempt.json` before the save call returned and before recording the browser-observed session ID. That let the monitor query a new notebook before submission/identity initialization was complete. The monitor's exception path created an attention flag; repeated watchdog attempts while identity was missing overwrote the original exception text with “Session identity unavailable; operator cancellation required.” The precise first API exception was therefore not retained. A startup race is supported by the code ordering and receipts; a specific HTTP error is not claimed proven.

Once the observed session ID was recorded, the watchdog acted on the existing visibility-loss flag and sent session-specific cancellation requests at **21:16:08.994** and **21:16:19.117 UTC**. These were two cancellation requests for the same allocation, not inference retries or additional submissions. The safeguard ended the run well before its deadline, but the startup sequence and exception preservation did not qualify reliable smoke monitoring. They must be reviewed before any newly authorized attempt. No automatic repair, resubmission or Cloud fallback followed.

The monitor confirmed **CANCEL_ACKNOWLEDGED, zero reserved quota and paid scaling false** at **21:16:19.354 UTC**. Independent audits at 21:17:10.309 and 21:18:19.018 confirmed the same terminal/released state and stable settled quota. Both owned monitor/watchdog processes exited; no background compute/controller remains from this task. The native timeout/deadline were not reached, so deadline-expiry behavior is not claimed tested. Session-specific cancellation and final release are observed.

## Resource accounting and forecast

The running observation temporarily showed 13,551.18352 used quota seconds; terminal and follow-up audits reverted to the pre-submission **13,522.881**. The final settled provider quota increment is **0 seconds**. This does not prove zero physical GPU activity; provisional accounting and worker execution were not recoverable.

For the scientific budget, charge both cards continuously from submission through the final independent release audit, including queue/setup and release-observation delay: **181.313 elapsed seconds × 2 = 362.626 device-seconds = 0.100730 device-hours**. This deliberately exceeds the first confirmed-release bound of 0.034249 device-hours and remains below the **3-device-hour** ceiling. Paid scaling remained false, free quota was sufficient, and provider expenditure was **$0**. No paid resource or credit purchase occurred.

**Measured full-experiment forecast: unavailable.** No load/turn/trajectory timing, token count, live memory or throughput measurement was returned, so the required eight-load, 256-trajectory forecast with 25% headroom and setup/idle/teardown plus 120-second shutdown reserve cannot be calculated. Do not substitute Phase I assumptions, zero measurements or a forecast inferred from cancellation duration. Conservatively deducting this attempt leaves **23.899270 device-hours** under the unchanged 24-device-hour Phase II ceiling; remaining budget is accounting, not execution approval.

## Preserved artifacts and stopping point

[Machine-readable result](../experiments/fisher_r1_phase2_smoke/live-v1/result.json), payload hashes, submitted metadata and minimal integration source accompany this report. Detailed submitted/published wrapper bytes, quota and monitor records, cancellation/release receipts, retrieved output and freeze verification stay in the ignored owner-only local `experiments/fisher_r1_phase2_smoke/live-v1/private/` directory, protected by an evidence hash manifest. Private research seed/mapping and the original untracked checkpoint remain preserved.

Validation was limited to static checks of the new integration, exact payload/source identity, receipt/accounting consistency, private-path exclusion and scoped diff checks; no completed CPU/statistical qualification was rerun. Live isolation, checkpoint/template/settings compatibility, max-context memory fit, numerical tool execution and four valid development terminal reports remain **unqualified**. Stop for investigator review of this operational NO-GO. A further attempt would require a new explicit investigator decision; no scored inference is authorized.
