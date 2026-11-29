# EXP-020C · One explicitly approved attended retry

On 29 November 2026 the user approved exactly one attended retry after version 1
was canceled while queued. Version 1, its zero-GPU-use result and its missed
manual-stop deadline remain preserved. This authorization supersedes the prior
no-retry restriction for one additional submission only. No further retry,
training or Stage 2 is authorized.

Before submission, Chrome access through `com.google.Chrome` succeeded. The
existing EXP-020C page and Active Events panel showed version 1 canceled and zero
active events. The already proven cancellation route is the matching EXP-020C
version card → More options → Stop Session. The notebook's Edit link exposes the
run ID without opening the editor. Immediately after the new submission, verify
its exact version/run identity in Chrome. That ID also permits cancellation via
the existing SDK's CancelKernelSession call. Never guess an ID or affect another
version/session. Chrome is restricted to this experiment's session controls.

Reuse the same scientific code, checkpoint/dataset version 1 and existing
bootstrap. Freeze a separate retry submission and receipt before execution;
create an exclusive local retry-attempt record before the single SDK push.
Original version 1 artifacts and submission freeze are never overwritten.

Keep the original startup admission window: 2,700 seconds total minus 2,220
seconds required remaining, hence at most 480 seconds from the frozen budget
start. A scheduled budget start immediately precedes submission, so the 45-minute
deadline is conservative relative to the actual SDK call. If still queued/not
started when this window expires, cancel promptly and verify the terminal state.
Do not spend the remaining 45-minute window waiting on an infeasible startup.
Attend with direct CLI/SDK status reads; use only short bounded calls and no new
monitoring infrastructure. Maintain working Chrome stop access as fallback.

The platform session timeout stays 2,400 seconds. Manual cancellation must occur
by 2,700 seconds from submission if the session remains active. Platform setup
and deallocation uncertainty remains accepted. If startup is timely, the same
three-smoke/300-second checks, finite logits, memory headroom, incremental KV
reuse and conservative projection ≤1,800 seconds govern admission to the one
1,800-second production pass. All 24 graphs, eight samples each, seeds, prompts,
parser, reward, sampling settings and GO/NO-GO criteria are unchanged. No fallback,
optimization, dependency installation or new model/checkpoint transfer.

Report the exact final version/session status, before/after GPU quota seconds,
any actual GPU/smoke/production measurements, and timing compliance separately
from version 1. No additional submission follows any outcome.
