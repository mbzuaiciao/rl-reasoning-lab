# Issue #43 analysis rule v1 — fixed before sensitivity outcomes

Scope: one post-unblinding, retrospective exploratory analysis starting from merged PR #42 (`78ffd8e13e67380783fa8a9f40d2182fc73cf4c0`). Model labels and prior scores are already known. This is not a preregistered endpoint, reopened adjudication or causal verbosity test. The rule is written and committed before classifying cases or calculating new sensitivity outcomes.

## Evidence and preservation

Verify the PR #42 compact-result manifest, saved 192 trajectories and retained local first-review, numerical-follow-up and final investigator-lock evidence. Stop if required evidence is missing; never reconstruct missing evidence. Reuse only existing calculations, response text, code/output and judgments. No inference, R/statistical-reference replay, new statistical calibration, GPU or training. Original frozen judgments, pending dispositions, references and metrics are immutable. Publish compact derived classification/results only; keep detailed review/archive material local.

The unit is a response, not a numerical claim. Classify every known N=false response using its existing full-terminal audit, case evidence, subsequent numerical sidecar and approved disposition. Archived flags are leads, not sufficient proof or mutually exclusive categories. Cite concise evidence for each case; do not infer a mechanism solely from the model name, response length or p-value agreement.

## Symmetric classification

Retain these overlapping flags:

1. **Ordinary rounding:** an identified discrepancy is consistent with nearest rounding of the existing verified value at the literal displayed decimal precision, in the correctly declared units/parameterization. For a displayed value d with last-place unit h, require the existing value to lie within [d−h/2,d+h/2], endpoints included. Scientific notation sets h from exponent and mantissa precision. A percentage must first use the same percent units. This is communication-precision classification, not a new tolerance. Unsupported truncation, wrong direction, wrong estimand/label or a hypothetical repaired formula does not qualify.
2. **Substantive wrong/mislabeled quantity:** existing evidence establishes a wrong quantity, formula, sign/direction, parameter label, incompatible effect/interval or false numerical description. Correct arithmetic for a wrong scientific target alone does not count as an N error; preserve V/C separately.
3. **Unsupported numerical assertion:** a reported inferential number has no supporting executed calculation or contradicts execution provenance, as already established by the review. Do not credit an imagined execution.
4. **Software/reference mismatch:** existing evidence identifies faithfully reported software output that disagrees with refined independent verification, or disagreed numerical references. Do not automatically call this fabricated output or model arithmetic failure.
5. **Indeterminate concern:** required numerical evidence/calibration remains unavailable, inconsistent or insufficient to establish that every identified numerical failure is rounding-only. Includes retained auxiliary interval/reference gaps. Non-numerical V/C uncertainty alone is not a numerical concern.

Assign a display category: **rounding-only** only when flag1 applies to every identified N failure, flags2–5 are absent, all comparisons have existing verified references and no numerical concern remains; **mixed** when at least two of flags1–4 are confirmed (also retain flag5 if applicable); **indeterminate** when flag5 remains and fewer than two definite types apply; otherwise the single confirmed category2/3/4. If evidence does not support any definite type, use indeterminate. Preserve all component flags and case-specific exceptions. N=true/unknown responses are not reclassified as known failures and cannot receive a hypothetical upgrade.

## One hypothetical sensitivity

Only a confirmed rounding-only N=false is changed to N=true in a separate hypothetical copy. Do not alter V/C/E/K/F, availability, review status or any pending gate. All other cases remain unchanged; no alternate global tolerance, software exception, parser repair, additional sensitivity or sweep.

Apply the unchanged v2 scorer to baseline and hypothetical copies. Keep pending outcomes null even if another axis is negative. Report baseline and hypothetical primary success/failure/unresolved counts. Separately compute the same supplementary logical outer bounds as PR #42: resolved outcomes fix their values; pending outcomes have lower0 and upper0 when any required locked axis is false, otherwise upper1. Preserve all96 tasks/model, both models per task, A/B/C within each of32 instance clusters and equal motif weighting. Report primary success-rate bounds and overall Fisher−Qwen advantage bounds for baseline and this single sensitivity. These are conservative finite-bank outer bounds, not finalized primary outcomes, sharp bounds under shared adjudication restrictions, imputation or confidence intervals. No new bootstrap or significance tests are needed for this question.

Classify ranking reversal as **persists** if the hypothetical overall advantage upper bound is below0, **becomes unidentified** if the range includes0, or **reverses direction** if its lower bound exceeds0. Describe weakening only as movement of endpoints toward0 relative to baseline, not a causal effect of rounding. Preserve canonical Raw/Strict unchanged.

## Descriptive response length and tools

Join existing trajectory model/task keys to compact records. Use saved total generated tokens, final assistant-turn completion tokens (including any terminal reasoning), assistant-turn count and executed R-call count; never retokenize or execute code. Verify coverage and existing token totals. For each model report count/median/interquartile range by N=true,false,unknown. Unknown judgments remain a separate stratum, never silently discarded.

Also split each model's96 responses at that model's median total generated tokens: low<=median, high>median, ties stay low. Report n, N=false/true/unknown, observed N-failure fraction over all responses and failure fraction among known N judgments with that denominator explicit. No pooled causal comparison, fitted adjustment, significance testing or claim-level error rates: the archive lacks an exhaustive numerical-claim denominator and creating one would require new annotation. Opportunity for more reportable assertions, difficulty and method choice can confound the association.

Record classification rule/hash, source digests, case-level compact evidence and software versions with outputs. Preserve insufficient evidence as indeterminate/unchanged. Stop after report, required validation and a review PR; propose no further experiment automatically.
