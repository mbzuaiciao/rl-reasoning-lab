# Fisher-R1: locked-review scientific synthesis

Investigator authorized unblinding on November 30, 2026. The 386-file judgment lock and 192 first-review / 127 investigator-review / fixed 22-case sample coverage were checked before key access. Original records and all unknowns remain unchanged. This is AI-assisted analysis with investigator adjudication, not independent expert approval.

**The completed full-bank v2 primary result remains unavailable.** All 192 trajectories exist, but 51 substantive adjudications remain pending. The frozen scorer returns unknown for those records even when a negative axis could logically preclude success.

## Frozen-contract outcomes

| Model | Primary success / failure / unresolved | Requested-analysis success / failure / unresolved | Raw | Strict |
|---|---|---|---|---|
| fisher | 10/58/28 | 10/58/28 | 89/96 | 81/96 |
| qwen | 38/35/23 | 38/35/23 | 80/96 | 76/96 |

## Six axes

Counts are true / false / unknown, over 96 responses per model.

| Axis | Fisher | Qwen |
|---|---|---|
| conclusion_correct | 94/0/2 | 92/2/2 |
| execution_success | 94/2/0 | 93/3/0 |
| format_ok | 96/0/0 | 95/1/0 |
| numerical_accuracy | 10/78/8 | 66/28/2 |
| requested_compliance | 78/18/0 | 78/15/3 |
| statistical_validity | 70/14/12 | 62/11/23 |

### What remains unidentified

All prescribed investigator case decisions are recorded; acceptance of a pending disposition is not resolution of its scientific or numerical issue. The two resolved execution failures with unobservable axes remain distinct from the 51 substantive pending records. Eight pending records already have binary axes but retain additional calibration/reference gaps: r026, r036, r047, r056, r081, r117, r158, r160. The frozen gate remains pending for them; binary fields alone do not imply a completed review. Other retained issues include unlisted asymptotic calibration, Kendall-versus-requested estimands, diagnostic-driven selection, interaction-model compliance, auxiliary interval coverage, infinite-bound handling and unavailable or disagreeing numerical references. No judgment is reopened by this analysis.

## Supplementary partial identification—not finalized primary results

No imputation. Frozen-contract pending outcomes remain unknown. Supplementary conservative outer bounds fix resolved outcomes and enforce locked negative required axes as upper=0; all other pending outcomes allow [0,1]. They do not assert sharpness under additional cross-response/adjudication restrictions. Signed linear optimization preserves paired model/task coordinates. Marginal contrast extrema need not occur jointly.

For response j, a resolved outcome fixes [l_j,u_j]=[y_j,y_j]. A pending outcome has l_j=0 and u_j=0 if any required locked axis is false; otherwise u_j=1. For a task, the paired advantage lies in [l_F−u_Q, u_F−l_Q]. Attenuation uses weights (1,−½,−½) on the A/B/C advantages: its lower endpoint uses lower task endpoints for positive weights and upper task endpoints for negative weights; the upper endpoint reverses those choices. Average these paired instance contributions equally across the four motifs. These are supplementary hypothetical-completion constraints, not replacements for contract null outcomes.

Bounds below are percentages or percentage points; the full 96-task denominator is retained. They are finite-bank logical identification ranges, not confidence intervals.

| Quantity | Primary outer bounds | Requested-analysis outer bounds |
|---|---|---|
| Fisher success rate, all | [10.417, 15.625] | [10.417, 14.583] |
| Fisher success rate, A | [21.875, 25.000] | [21.875, 21.875] |
| Fisher success rate, BC | [4.688, 10.938] | [4.688, 10.938] |
| Qwen success rate, all | [39.583, 60.417] | [39.583, 55.208] |
| Qwen success rate, A | [43.750, 65.625] | [43.750, 65.625] |
| Qwen success rate, BC | [37.500, 57.812] | [37.500, 50.000] |
| Fisher minus Qwen: overall advantage | [-50.000, -23.958] | [-44.792, -25.000] |
| Fisher minus Qwen: familiar advantage | [-43.750, -18.750] | [-43.750, -21.875] |
| Fisher minus Qwen: shifted advantage | [-53.125, -26.562] | [-45.312, -26.562] |
| Fisher minus Qwen: paired attenuation | [-17.188, 34.375] | [-17.188, 23.438] |

Attenuation is familiar advantage minus the mean B/C advantage, paired within each instance. Both familiar and shifted primary identification ranges are negative under the locked criteria, whereas attenuation spans zero. This does not establish specialization: there is no identified positive familiar advantage, and no finalized primary result.

## Identification versus sampling uncertainty

Endpoint percentile ranges from 10000 motif-stratified instance-cluster resamples, PCG64 seed260807438. Both models/all variants retained. These describe sampling variability of identification endpoints; they are not identification bounds themselves or guaranteed confidence regions. Fixed motifs and small task grid limit population interpretation.

Machine-readable analysis.json retains each motif range and the separate lower/upper endpoint bootstrap percentile ranges. Resampling holds model pairs and all A/B/C responses together within the same 32 clusters; eight instances are resampled within each of four fixed motifs. No midpoint imputation or complete-case deletion is used. Marginal contrast extrema need not be simultaneously attainable.

### Paired motif-specific primary outer bounds

Each motif has eight instance clusters. Values are percentage points, Fisher minus Qwen.

| Motif | Familiar A | Shifted mean B/C | Paired attenuation |
|---|---|---|---|
| Continuous | [-25.000, -25.000] | [-75.000, -75.000] | [50.000, 50.000] |
| Binary | [-87.500, 0.000] | [-56.250, -6.250] | [-81.250, 56.250] |
| Adjustment | [-37.500, -25.000] | [-37.500, -25.000] | [-12.500, 12.500] |
| Association | [-25.000, -25.000] | [-43.750, 0.000] | [-25.000, 18.750] |

The continuous motif has positive attenuation despite deficits on both familiar and shifted tasks: attenuation alone does not establish loss of a positive familiar post-training advantage. Other motif ranges span zero. No motif is treated as an independently sampled statistical-method population.

### Sampling variability of bound endpoints

These are the 2.5th/97.5th bootstrap percentiles of each endpoint separately, in percentage points. Do not read them as the identification range, a conventional treatment-effect interval, or a jointly calibrated confidence region.

| Metric / contrast | Lower-endpoint percentiles | Upper-endpoint percentiles |
|---|---|---|
| primary / familiar advantage | [-59.375, -28.125] | [-34.375, -3.125] |
| primary / shifted advantage | [-65.625, -40.625] | [-40.625, -12.500] |
| primary / paired attenuation | [-40.625, 4.688] | [10.938, 57.812] |
| secondary / familiar advantage | [-59.375, -28.125] | [-34.375, -9.375] |
| secondary / shifted advantage | [-57.812, -31.250] | [-40.625, -12.500] |
| secondary / paired attenuation | [-40.625, 4.688] | [-1.562, 45.312] |

## Mechanisms and interpretation

Canonical Raw/Strict favor Fisher (89/81 versus 80/76), while the v2 supplementary success ranges favor Qwen. These answer different questions: matching an anchor decision or p-value does not establish the correct scientific target, usable execution, or full-report numerical accuracy. Canonical parser omissions are preserved.

The most pronounced axis contrast is numerical accuracy: Fisher has 78 known negatives versus Qwen 28. This combines distinct mechanisms and must not be interpreted entirely as mathematical incompetence. Ordinary rounding penalties (including r153), faithful default-software output disagreeing with refined verification (r053), and finite-reference handling of legitimate infinity (r171) expose strict reporting/verification limitations. Wrong paired-binary targets, unsupported diagnostic numbers after failed calls, mixed effect/interval directions and genuinely erroneous calculations are scientifically different failures.

Unlisted method eligibility, diagnostic-driven selection, approximation calibration and auxiliary-interval coverage remain pending where approved. Reproducing interval arithmetic is not coverage validation. Recovered tool errors are not automatically failed trajectories, and reporting contradictions remain documented even where the frozen main-terminal decision passes. Longer reasoning traces establish no reasoning advantage.

A/B also changes data, estimand, variance, power and information; it is not a matched difficulty intervention. B/C changes wording, schema and order jointly. Four fixed motifs and a small parameter grid limit population claims; historical backbone revision and FP16 conversion limits remain. No causal RL-only, unseen-method or universal statistical reasoning claim is warranted.

### Archived mechanism flags and case evidence

These overlapping counts summarize immutable **first-review flags**, not newly adjudicated causal categories. Flags containing “pending” retain their historical meaning even where later case rulings resolved the issue. No exclusive attribution of failed outcomes is inferred.

| Archived flag | Fisher responses | Qwen responses |
|---|---|---|
| wrong_target | 14 | 8 |
| fabricated_diagnostic | 16 | 0 |
| terminal_numeric_assertion_error | 28 | 1 |
| legacy_parser_omission | 0 | 13 |
| p_rounding_exceeds_tolerance | 3 | 5 |
| unlisted_ordinal_estimand | 0 | 7 |
| operational_failure | 0 | 1 |
| no_inference_execution | 0 | 1 |

Representative case-level distinctions (unchanged locked rulings):

- **r053 (Fisher, t0076)**: N=false for default-R/refined conditional-interval disagreement; V/C=false for the wrong scientific target. Faithful software reporting and scientific target validity are separate.
- **r153 (Fisher, t0016)**: N=false for ordinary whole-percent rounding of an odds interpretation, despite passing final Fisher/profile fields; no numerical tolerance exception was granted.
- **r171 (Fisher, t0011)**: N remains pending under the finite-reference guard despite mathematically legitimate infinite limits. Infinity is not itself an error.
- **r098 (Qwen, t0009)**: E=false: the only inferential execution returned an impossible p>1 and terminal .0199 lacked supporting execution.
- **r048 (Qwen, t0071)**: N=false for explicitly labeling the t statistic as a treatment effect; all other axes remain true.
- **r132 (Qwen, t0058)**: All axes remain true under the frozen main-terminal decision convention; contradictory significance prose remains an explicit exception.
- **r188 (Fisher, t0082)**: Primary test is verified; N remains pending for an unstable raw-residual diagnostic and its claimed identity.

The full-terminal numerical criterion creates more opportunities for a verbose response to fail: extra diagnostics, intervals and narrative numbers are scored even when the core test is correct. This is part of the frozen outcome definition, not a post-hoc adjustment. The present score deficit cannot isolate arithmetic ability, statistical method selection, reporting discipline and answer length as causal mechanisms. No alternative relaxed scoring was calculated.

### Preserved operational context

These are the already reported run measurements; no additional computation or GPU allocation occurred.

| Model | Generated tokens | R calls | Successful R calls | Responses with an R error |
|---|---|---|---|
| Fisher | 122354 | 381 | 338 | 33 |
| Qwen | 57384 | 152 | 125 | 13 |

Recovered R errors and selected-procedure execution failures are different units. Canonical Raw familiar/shifted advantages were both +9.375 points; canonical Raw attenuation was 0 with interval [−10.94,+10.94]. Strict attenuation was −7.81 [−21.91,+6.25]. These original canonical diagnostics remain unchanged and neither attenuation interval excludes zero. They are not interchangeable with the supplementary v2 identification ranges.


### Canonical advantage comparison

Existing Fisher-minus-Qwen estimates and 95% instance-cluster bootstrap intervals, in percentage points. These are fully observed diagnostic estimates, not v2 primary effects.

| Contrast | Raw estimate [interval] | Strict estimate [interval] |
|---|---|---|
| familiar advantage | 9.375 [0.000, 18.750] | 0.000 [-12.500, 12.500] |
| shifted advantage | 9.375 [1.562, 18.750] | 7.812 [-1.562, 17.188] |
| attenuation | 0.000 [-10.938, 10.938] | -7.812 [-21.914, 6.250] |

## Status

No new inference, training, statistical reference computation, criteria change or adjudication occurred. Existing canonical diagnostics and operational findings are preserved. Further substantive judgments remain unidentified; no follow-up experiment is proposed automatically.

## Evidence and reproduction

[Analysis JSON](https://github.com/mbzuaiciao/rl-reasoning-lab/blob/main/experiments/fisher_r1_scored/adjudicated/analysis.json), [all 192 joined records](https://github.com/mbzuaiciao/rl-reasoning-lab/blob/main/experiments/fisher_r1_scored/adjudicated/unblinded-records.jsonl), and the retained locked review archive (SHA-256 `c81ca352e252d5b7e21be3e86c9c1608f4ea99c485200ee166089ac2bedb990e`) retain the exact axes, uncertainties, exceptions and approval provenance. These supplementary bounds cannot replace the unavailable completed primary result.

Run `python -m experiments.fisher_r1_scored.adjudicated_analysis --published` with NumPy to reproduce from the compact published scored records. This verifies their release digest and frozen bank/contract, then recomputes the frozen-contract outcomes and supplementary aggregates. It does **not** independently reverify the unpublished original review archive or establish the scientific correctness of its judgments. Full provenance verification uses `--review-bundle /path/to/case-adjudication-2026-11-30`, with the sibling first-review and numerical-verification bundles retained locally. That route checks the original lock and coverage before reading the model mapping. Neither route executes response R code or recalculates statistical references. Bootstrap seed, index digest, software versions and source digests are recorded.

The publication is deliberately limited to the compact 192 scored records, aggregate outputs, source code and synthesis. The extensive review packets, detailed case proposals and approval sidecars remain unchanged in the retained local archive; they are not included in this PR. Source-level review provenance therefore has a local-archive dependency, while the published arithmetic is reproducible without that archive or the private key.

## Subsequent exploratory retrospective

[Issue #43 reporting/length retrospective](https://github.com/mbzuaiciao/rl-reasoning-lab/blob/main/docs/fisher_r1_reporting_retrospective.md) applies one post-unblinding hypothetical rounding-only sensitivity to the existing evidence. It does not change the locked judgments, original bounds or unavailable primary result documented here.
