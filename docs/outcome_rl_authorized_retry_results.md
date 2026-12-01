# Outcome-RL investigator-authorized retry

November 30, 2026 (PST) · base main `9b470c0`, merged PR #53.

## Separate pre-execution authorization

The investigator approved the numerical portability correction and explicitly authorized **exactly one retry**, after merger confirmation, of the original RL technical feasibility workload. [authorization.json](../experiments/outcome_probe/retry/authorization.json) records this separate authorization before submission. PR #52's failed session 376450836 and every prior result/source artifact remain unchanged. This authorization adds no automatic retry or A/B pilot.

The scientific freeze, development prompts/references, checkpoint revision, staged archive, R_B=D reward, hyperparameters, seeds, generation limits, update caps and feasibility criteria are preserved. The only corrected implementation is the approved PR #53 reference-integrity check. The effective configuration still uses the previously approved operational target of **7,200 device-seconds**, counting both allocated T4s even though only one is visible to the runner.

Existing Kaggle facilities and the unchanged PR #52 bootstrap/monitor are reused: native timeout **3,000 s**, 30-second status/quota monitoring, cancellation by **submission+3,300 s**, and immediate stop on failure/resource concerns/completion. Cancellation latency is not guaranteed; this is a monitored budget, not a release guarantee. Separate terminal API/quota/browser checks are required because CANCEL_REQUESTED is an intermediate state.

The retained planning estimate is load/bootstrap 420 s, diagnostics 768 s, training 1,068 s and save/reload 120 s: 2,376 s, or **3,090 s / 51.5 min / 1.717 device-hours** with 25% contingency and a 120 s reserve. The 8 aggregate-output-tokens/s assumption and 300 s update allowance remain unmeasured planning assumptions; PR #52 measured only early bootstrap. The native timeout deliberately precedes the contingency tail. No dependency installation or weight download is planned.
