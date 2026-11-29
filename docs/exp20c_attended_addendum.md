# EXP-020C · Approved attended allocation policy

The user explicitly approved one attended Kaggle GPU attempt on 29 November
2026, with the existing 2,400-second session timeout and manual session stop by
2,700 seconds from submission. Platform setup/deallocation uncertainty is
accepted. This supersedes only the frozen protocol's requirement to prove a
strict total-allocation guarantee. It does not claim that guarantee exists.

The private checkpoint/source dataset remains version 1, with all remote hashes
verified. Its approved archive and all 25 frozen scientific source/fixture/
protocol files remain unchanged. The separately frozen bootstrap implements the
explicit attended admission exception, recording `allocation_cap_verified=False`
and the user's exception/uncertainty acceptance. It uses the unchanged runner's
setup timer, smoke requirements, memory/cache/finite-logit checks, conservative
projection, raw saving, original reward gate and 1,800-second production limit.
No admission boolean is fabricated to bypass the historical hard-cap policy.

Freeze this addendum, bootstrap, tests, exact rendered submission and admission
receipt before any inference. Submission uses the existing authenticated Kaggle
CLI/SDK, private execution, Internet disabled, T4, and exactly 2,400-second session
timeout. Refresh quota (reserve 5,400 GPU-seconds for possible T4 x2 allocation),
verify attachment metadata, and create the exclusive local attempt record before
submitting once. Actual GPU, free memory and installed software are checked by
the original runner before any smoke inference. Failures stop BLOCKED, without
retry, dependency installation, model/device substitution or another submission.

Attend the single attempt with direct platform status/log calls in this task;
no monitoring service, background watchdog or automation is introduced. Stop the
session manually by the 2,700-second submission deadline if it remains active;
if it terminates sooner, verify terminal status instead. Return the exact saved
version's outputs/logs and before/after quota measurements. Distinguish actual
platform/quota consumption from process and submission elapsed time, and disclose
unavailable measurements or platform rounding. Never infer precise GPU seconds
from a rounded quota display.

No scientific threshold, graph, prompt, seed, sample count, numerical setting,
smoke cap or production limit changes. One attempt only; no retries, training,
paid resources, further sweep or Stage 2.
