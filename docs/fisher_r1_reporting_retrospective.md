# Fisher-R1 retrospective: reporting failures and response length

Post-unblinding exploratory analysis for [Issue #43](https://github.com/mbzuaiciao/rl-reasoning-lab/issues/43), based on merged PR #42. **The ranking reversal weakens but persists under the single narrow rounding-only sensitivity.** This is not a finalized primary result, new adjudication or causal verbosity test. All original judgments and results remain unchanged.

## Rule and evidence

The [classification/sensitivity rule](https://github.com/mbzuaiciao/rl-reasoning-lab/blob/main/experiments/fisher_r1_scored/retrospective/rules.md) was committed as `b3d79bf` before classification or new outcome calculation. Model identities and baseline results were already known; this is not preregistration. All 192 saved trajectories and compact records, the 386-file locked adjudication bundle and the retained numerical evidence were available. No missing evidence was reconstructed and no statistical reference calculation was rerun.

The unit is a response. Known N failures receive overlapping flags for ordinary rounding, substantive wrong/mislabeled quantities, unsupported numerical assertions, software/reference mismatch and indeterminate concern. A hypothetical N pass requires **every identified numerical failure** to be nearest rounding of an existing verified value at the literal displayed precision, with no additional numerical concern. Wrong labels/directions, unsupported numbers and unresolved numerical calibration/reference gaps prevent eligibility. Non-numerical V/C uncertainty is preserved separately.

## Failure classifications

Each exclusive category below is over the original known N=false responses; mixed means at least two definite types. Indeterminate means unresolved classification concern remains, not that a known error is excused. Component flags overlap.

| Exclusive category | Fisher (78 failures) | Qwen (28 failures) |
|---|---:|---:|
| rounding only | 19 | 6 |
| substantive | 15 | 14 |
| unsupported | 14 | 0 |
| software reference | 1 | 0 |
| mixed | 24 | 8 |
| indeterminate | 5 | 0 |

| Overlapping flag | Fisher /78 | Qwen /28 |
|---|---:|---:|
| rounding | 31 | 11 |
| substantive | 36 | 22 |
| unsupported | 26 | 3 |
| software reference | 13 | 0 |
| indeterminate | 17 | 0 |

Original numerical judgments over all 96/model are Fisher **10 true /78 false /8 unknown**, Qwen **66/28/2**. Unknown N cases are outside the known-failure classification, not recoded. Rounding occurs in 31 Fisher and 11 Qwen failures, but only 19 and 6 respectively are confirmed rounding-only; the remaining 12 and 5 have another error type or concern.

Examples distinguish the mechanisms:

- **r038:** p=.0136 is nearest rounding of existing .013634108, but fails the original full-terminal numerical tolerance. It qualifies hypothetically; the unsupported qualitative sensitivity claim remains an exception.
- **r153:** 67% is ordinary whole-percent rounding of the existing 66.805720% odds increase. Completed Fisher/profile verification removed prior numerical gaps. It qualifies hypothetically; original N=false remains frozen.
- **r066:** coefficient .095 rounds normally, but interval upper .372 is not nearest rounding of existing .371305820. Mixed; no upgrade.
- **r045/r149:** ordinary p/interval rounding coexists with a quantitatively misparameterized transition-ratio or reversed OR interpretation identified in the archive. Mixed; scientific target negatives remain.
- **r056:** ordinary rounding coexists with unresolved diagnostic identity/calibration and numerical reproduction. Indeterminate; no upgrade. r047/r081/r158 likewise retain interval-calibration concerns.
- **r053:** faithfully reported default-R upper 442.0342 disagrees with refined 444.456632. This is software/reference mismatch, not ordinary rounding or invented output. r171 remains N=unknown for legitimate infinite limits versus the finite-reference guard; it is not a known failure.
- **r078:** an unsupported sensitivity number and wrong interval are distinct from rounding. **r048** mislabels t as an effect. Neither qualifies.

Case-specific evidence, numerical rounding comparisons, source digests and every overlapping pattern are retained in the compact artifacts. Historical first-review gaps are treated as resolved only where completed numerical evidence and final case records support that; no pending judgment is reopened.

## Single hypothetical sensitivity

Only 25 known N=false values hypothetically pass (19 Fisher, 6 Qwen). V/C/E/K/F, availability and all adjudication gates remain unchanged. The two additional Qwen N passes outside its four new confirmed successes retain a wrong target (r079) or pending validity/noncompliance (r151). The 51 substantive pending dispositions remain pending in both models.

| Primary outcome counts (success/failure/unresolved) | Original | Hypothetical rounding-only |
|---|---|---|
| Fisher /96 | 10/58/28 | 29/39/28 |
| Qwen /96 | 38/35/23 | 42/31/23 |

| Supplementary logical outer bound | Original | Hypothetical rounding-only |
|---|---|---|
| Fisher success rate (%) | [10.417, 15.625] | [30.208, 35.417] |
| Qwen success rate (%) | [39.583, 60.417] | [43.750, 65.625] |
| Overall Fisher−Qwen advantage (percentage points) | [-50.000, -23.958] | [-35.417, -8.333] |

The hypothetical overall advantage still has a negative upper endpoint, so the reversal **persists**, with both endpoints closer to zero. These conservative finite-bank outer bounds retain all 96 tasks/model and paired differences within the 32 instance clusters, keeping A/B/C together and weighting motifs equally. They are not confidence intervals or sharp bounds under shared family adjudication restrictions. No new bootstrap, formal association test or sensitivity sweep was performed.

**The completed full-bank primary remains unavailable under the frozen contract.** Its original outcomes stay null while adjudication is pending. Supplementary bounds may enforce a known negative axis without changing that disposition. Canonical Raw/Strict remain Fisher 89/81 versus Qwen 80/76, each /96; the hypothetical rule changes neither diagnostic.

## Length and tool use: descriptive association

Tokens are saved generation counts, including reasoning/code/report text; final-turn tokens include any terminal reasoning, not just final-answer prose. Values below are medians [25th,75th percentiles]. Each row reports its full stratum denominator.

| Model / original N | n | Total generated tokens | Final assistant-turn tokens | R calls |
|---|---:|---|---|---|
| Fisher / True | 10 | 1144.5 [1061.75, 1255.25] | 352.5 [329.5, 406.75] | 4 [4, 4] |
| Fisher / False | 78 | 1260.5 [1129.5, 1385.75] | 354 [321, 378.75] | 4 [4, 4] |
| Fisher / unknown | 8 | 1398.5 [1210, 1466.75] | 306.5 [290.25, 316.5] | 4 [4, 5.25] |
| Qwen / True | 66 | 512.5 [433.75, 601.5] | 281 [227, 340.5] | 1 [1, 1.75] |
| Qwen / False | 28 | 582.5 [469, 745.25] | 319.5 [260.75, 363.25] | 1 [1, 2.25] |
| Qwen / unknown | 2 | 2032 [1348.5, 2715.5] | 190 [100, 280] | 4.5 [2.75, 6.25] |

Assistant-turn medians are 5 for every Fisher N stratum and 2 for Qwen true/false (6 for its two unknowns); all interquartile ranges are in the JSON. Tool counts include failed calls and never confer execution credit.

The rule-defined within-model median split uses total-token cutoffs 1253 for Fisher and 523.5 for Qwen, low<=cutoff and high>cutoff.

| Model / length band | n | N false/true/unknown | Observed failures /all | Failures /known N |
|---|---:|---|---|---|
| Fisher / low | 48 | 38/7/3 | 38/48 (79.2%) | 38/45 (84.4%) |
| Fisher / high | 48 | 40/3/5 | 40/48 (83.3%) | 40/43 (93.0%) |
| Qwen / low | 48 | 12/36/0 | 12/48 (25.0%) | 12/48 (25.0%) |
| Qwen / high | 48 | 16/30/2 | 16/48 (33.3%) | 16/46 (34.8%) |

Both models have a higher observed failure fraction in their longer half; this is an association, not an identified verbosity effect. Fisher final-turn medians are almost identical for N=true/false despite different full-trajectory medians. Task difficulty, method/sensitivity choice, tool errors and additional numerical assertions can confound length. Unknown cases are explicitly retained; both Qwen unknowns fall in the higher-token half, and n=2 limits interpretation. The 192 responses are not independent sampling units: variants/models share 32 underlying instances.

**No claim-level error rate is available.** Existing records identify failures but contain no exhaustive numerical-claim inventory; tokens and tool calls are not claim denominators. Creating such an inventory would require additional annotation outside this stage.

## Interpretation and reproducibility

The locked framework evaluates statistical target/assumptions and the full reported numerical content (including narrative restatements, using the unchanged tolerance 1e−6 + 1e−3×|reference|), whereas canonical diagnostics reward anchor-decision/p agreement. Ordinary reporting precision contributes materially to the numerical penalty, but it does not explain it completely under this single conservative sensitivity. Known substantive errors, unsupported assertions and unresolved verification/calibration remain distinct. More extensive answers expose more assertions to the frozen rule, but these data do not identify the causal contribution of reporting burden, model ability or RL post-training.

Classification is AI-assisted, post-hoc and model-unblinded, with semantic judgments about quantities and mixed cases. Nearest-rounding eligibility is not investigator scoring approval or a proposed new tolerance. The strict displayed-precision rule excludes approximate but non-nearest numbers; unexamined broader tolerances/software exceptions could behave differently and were not calculated. Existing A/B difficulty/power imbalance, B/C dependence, four fixed motifs and historical-backbone/FP16 limitations remain. No primary, universal transfer/specialization or causal RL claim is added.

Run `python -m experiments.fisher_r1_scored.retrospective_analysis` using the existing NumPy environment. Compact classifications and committed PR #42 trajectories reproduce the arithmetic; `--archive /path/to/retained/review` additionally checks the locally retained source digests and investigator lock. Detailed archive packets remain local and are not exported. Classification semantics depend on that archive; public reproduction does not independently validate them. `rules.md`, `classifications.jsonl`, `sources.json`, `results.json` and `response-measures.csv` are under `experiments/fisher_r1_scored/retrospective/`. The rule commit and SHA-256 digests document sequencing and provenance.

No new inference, training, GPU execution, reference computations, adjudication changes or follow-up experiment occurred.

Validation: 33 focused Python analysis/scoring/packaging tests; Ruff checks and formatting on new Python files; 11 frontend tests; Astro check with no errors/warnings/hints; 29-page production build. The full research suite was not invoked because it includes dataset recalibration/reference regeneration outside this authorization. Source-hash checks and byte-identical reproduction preserve the fixed rule and original results.
