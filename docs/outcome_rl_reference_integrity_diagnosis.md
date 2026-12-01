# Outcome-probe reference-integrity diagnosis

November 30, 2026 (PST) · base main `ce6de13`, merged [PR #52](https://github.com/mbzuaiciao/rl-reasoning-lab/pull/52).

**Diagnosis: exact floating-point equality rejects six last-bit p-value differences.** The original failure reproduces in the same hash-verified PR #51 environment. Every discrepancy against the frozen references and retained independent R results is below the existing absolute **1e-8** qualification tolerance. All method labels, degrees of freedom and reference decisions agree exactly. A minimal tolerance correction is justified; the failed GPU attempt is not retried and training feasibility remains NOT_ESTABLISHED.

## CPU reproduction and complete comparison

The private [CPU diagnosis, version 1](https://www.kaggle.com/code/chingchao/outcome-probe-reference-diagnosis-cpu/1) restores the **same** `probe-runtime.tar.gz` used by PR #52, SHA-256 `d3751604772259d1419065574843f3291d7c4b3bc879621de394789d1eeec8d9`, at its fixed `/kaggle/working/probe-runtime` prefix. No package resolution, installation or checkpoint attachment occurs. The notebook requests GPU=false, TPU=false, internet=false, and no model sources. It runs the unchanged pre-correction helper and qualified verifier against the original 16-item bank; source/file hashes are checked before comparison.

Measured interpreter/runtime: **CPython 3.11.14**, Linux x86-64/glibc 2.39, NumPy **2.2.6**, SciPy **1.16.3**. Metadata also confirms the staged direct package pins, without importing training libraries. The imported-training-module list is empty. The parent CPU image is the pinned PR #51 CPU image; the numerical interpreter and installed packages come from the exact staged archive, not the parent image. The investigation does not claim to reproduce the GPU host kernel or CUDA runtime, neither of which participates in this CPU reference check.

The unchanged `load_bank()` again raises **`ValueError: Reference drift; stop for review`**. Direct calls to the unchanged qualified `reference()` then compute every field for every original prompt, without stopping at the first unequal float. The complete [comparison receipt](../experiments/outcome_probe/diagnosis/receipts/reference-comparison.json) retains **all 80 numerical field comparisons** (16 × effect/SE/statistic/p/df), exact categorical checks, every frozen/recomputed/R value, all three pairwise absolute differences and environment/source identities. References are read, never regenerated or rewritten.

These are **all six recomputed-versus-frozen mismatches**; the first is d05.p:

| Task | Field | Frozen | Staged recomputation | Absolute difference | Retained R | Recomputed−R absolute |
|---|---|---:|---:|---:|---:|---:|
| d05 | p | 0.009790219277894507 | 0.009790219277894504 | 3.4694469519536142e-18 | 0.00979021927789452 | 1.5612511283791264e-17 |
| d06 | p | 0.17715749424242358 | 0.17715749424242372 | 1.3877787807814457e-16 | 0.177157494242424 | 2.7755575615628914e-16 |
| d07 | p | 0.2939002173247866 | 0.29390021732478666 | 5.5511151231257827e-17 | 0.293900217324784 | 2.6645352591003757e-15 |
| d09 | p | 0.18362766321931165 | 0.18362766321931173 | 8.3266726846886741e-17 | 0.183627663219312 | 2.7755575615628914e-16 |
| d13 | p | 0.2137551635576195 | 0.21375516355761945 | 5.5511151231257827e-17 | 0.213755163557619 | 4.4408920985006262e-16 |
| d15 | p | 0.016247715300954837 | 0.016247715300954844 | 6.9388939039072284e-18 | 0.0162477153009551 | 2.5673907444456745e-16 |

For the other ten tasks (d01–d04, d08, d10–d12, d14, d16), every recomputed field equals its frozen value exactly. All 16 effects, SEs and statistics are bitwise-value equal to their parsed frozen numbers; df equals 11 or 22 exactly throughout. Only the six p-values above differ. Largest recomputed–frozen difference: **1.3877787807814457e-16**, at d06.p.

Both recomputed–R and frozen–R comparisons have 60 nonzero numerical differences across the 80 cells. Their shared maximum is **1.176836406102666e-14**, at d07.statistic. All are within 1e-8. The full receipt lists every one, including zeros, rather than limiting R validation to the six p-value mismatches. R's retained decimal table is used as published; no new R run, reconstructed samples or replacement reference bank is generated.

All **16 decisions** match frozen and R decisions exactly; each still uses strict unrounded p<.05. All **16 df** match R exactly. All **16 test labels** match the frozen design exactly. The retained R table does not contain a method-label column: R method agreement is established from the unchanged, hash-pinned [R bridge](../experiments/outcome_probe/check_development.mjs), which calls `t.test(..., paired=design==paired_gaussian, var.equal=!paired)`. The receipt labels this mapping `R_test_from_design` rather than pretending R emitted a method label.

This establishes a numerical portability failure in an over-strict equality guard. It does not isolate a particular SciPy routine, compiler or math-library instruction as the cause of the last-bit p-value variation. There is no observed statistical disagreement or decision change.

## Minimal proposed correction

In [probe.py](../experiments/outcome_probe/probe.py), replace only the development-bank dictionary's exact float comparison with `math.isclose(..., rel_tol=0.0, abs_tol=1e-8)` for **effect, SE, statistic and p**. Keep the reference key set, method, df and decision comparisons exact. NaN/infinity still fail. This uses the absolute tolerance already recorded in [PR #48 qualification](../experiments/statistical_verifier/qualification/comparison.json) and the existing retained-R validation; it introduces no larger or relative tolerance.

The correction changes neither reference computation nor scoring. The qualified verifier/contract, outcome-only reward R_B=D, original `development.json`, prompts, `config.json`, `freeze.json`, original runner, R bridge/results/runtime and all PR #52 source/results artifacts remain byte-for-byte unchanged. Only the existing operational amendment's current `probe.py` source digest is refreshed so its established integrity check recognizes the corrected helper. Its historical authorization text/settings are not expanded. Original pre-correction source remains preserved by the PR #52 submitted payload and Git history, digest `932411203c60f4780ffcbca3d4157148f399e1217b2312390367eb63f0a12e22`.

The regression test replays **all 16 measured staged-environment references** against the unchanged frozen bank; it confirms the former equality check would reject them and the corrected check accepts them. Four-field boundary fixtures use neighboring representable floats immediately inside/outside the absolute 1e-8 limit. Separate fixtures reject a method, df or decision change, NaN and infinity. **141 focused CPU tests pass** (54 probe + 87 unchanged verifier tests); targeted lint/format, source syntax, receipt hashes and documentation links pass. Correction tests run in the existing workstation CPU test environment; the actual diagnosis values come from the staged Linux environment. No second remote validation or technical-probe attempt is implied.

## Provenance, resources and review boundary

[Submission](../experiments/outcome_probe/diagnosis/receipts/submission.json), [published CPU metadata](../experiments/outcome_probe/diagnosis/receipts/published-metadata.json), [published-source verification](../experiments/outcome_probe/diagnosis/receipts/published-source-sha256.json), [restoration/execution receipt](../experiments/outcome_probe/diagnosis/receipts/diagnosis-receipt.json) and [resource audit](../experiments/outcome_probe/diagnosis/receipts/terminal-resource-audit.json) document the run. The submitted diagnostic source SHA-256 is `33c0bc3abbaaa0d33b0a9980d272dfe1a074105fe77a92215af755cd9e96ae7d`, independently matched to the published version. The small [comparison script](../experiments/outcome_probe/diagnosis/compare.py) and [standard staging wrapper](../experiments/outcome_probe/diagnosis/kaggle_cpu_check.py) are retained as one-off provenance, with no trainer or general orchestration added. Only this CPU job's restored runtime/source copies are removed before output export; the hosted original archive remains unchanged.

CPU script wall time was **106.22 seconds**, including restoration and cleanup. Kaggle reports **COMPLETE**, no failure, **zero GPU-quota delta**, zero reserved GPU time, and paid scaling disabled. No GPU allocation, model-weight download, model inference, optimizer construction/update, training, scientific A/B evaluation or automatic retry occurred. No current repository or applicable parent AGENTS.md was found; the host AGENTS.md was read and empty. The included Codex allowance is not exposed by the tools; no exhaustion signal or paid-credit purchase/top-up was observed.

Stop for investigator review of this diagnosis and proposed correction. The one-shot GPU authorization remains consumed. This PR authorizes no further execution and does not change any feasibility conclusion from PR #52.
