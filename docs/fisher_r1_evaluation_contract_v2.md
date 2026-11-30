# Fisher-R1 evaluation contract v2.0.0: S1/S2 addendum

Status: **S1/S2 contract decisions implemented and frozen for review; human statistical approval pending; inference unauthorized.** This is an AI-assisted amendment following [PR #36's review](fisher_r1_statistical_review.md). It does not provide independent human expert approval.

The operative specification is [contract.json](../experiments/fisher_r1_contract_v2/contract.json), with [pure scoring helpers](../experiments/fisher_r1_contract_v2/scoring.py) and a separate [v2 freeze](../experiments/fisher_r1_contract_v2/freeze.json). It applies to the existing 96-task bank, whose parent freeze SHA-256 is `9f54bf7e8bf3fa8c0819dab279652df92dc761284092fcfcb8966e01b3d4eb76`. No task, seed, canonical answer, original scoring file, original freeze, [protocol](fisher_r1_pilot_protocol.md), preparation source or prior conclusion is changed. V2 supersedes only the admissibility, judgment-axis and success-composition clauses; all task weights, sample counts, generation/inference budgets and stopping gates remain inherited. Results from different scoring versions must not be mixed.

No applicable `AGENTS.md` was found in the current checkout or its applicable parents. This change performs integrity checks and focused scoring tests only: no regeneration, rebalancing, comprehensive numerical audit, new inference infrastructure, weights, models, GPU execution or training.

## S1: resolved admissibility and verification rules

The following are **conditionally admissible scientific procedures**, not conclusions inferred from a method name. The reviewer must inspect executed code, the actual sample/variable roles, estimand/null, sidedness, assumptions and result provenance. The registry covers a small set of relevant procedures and equivalent implementations; it is not an exhaustive catalogue. A different procedure's p-value is checked against that procedure's own independently verified result, not the canonical answer.

| Task scope | Admissible procedures / equivalents | Requested-procedure compliance |
|---|---|---|
| Continuous A | Welch with separate variances and fractional Satterthwaite df | Yes |
| Continuous B/C | Paired t / one-sample t on within-row differences; exact sign test when the reasoning explicitly uses stated Gaussian symmetry to equate mean and median | Yes; a generic median-only answer does not establish the requested mean inference |
| Binary A | Probability-ordered two-sided Fisher; unconditional Boschloo with the fixed twice-minimum-one-sided convention | Yes |
| Binary B/C | Exact conditional McNemar / two-sided Binomial(discordants, 0.5) | Yes |
| Adjustment A | Unadjusted Gaussian coefficient t, pooled t, or one-df nested F; also adjusted additive Gaussian coefficient t/F under this bank's verified DGP, where randomization equates its coefficient with the population marginal contrast | Unadjusted: yes. Adjusted: **no**, because the question expressly excludes conditioning on baseline |
| Adjustment B/C | Gaussian arm coefficient t/F controlling for baseline; reduced model retains baseline | Yes. An unadjusted marginal analysis does not answer the conditional target |
| Association A | Pearson correlation t, equivalent simple-slope t or one-df F | Yes |
| Association B/C | Average-rank Spearman asymptotic t, equivalent rank-regression/Pearson-on-ranks t or F; exact or prespecified Monte Carlo pairing-permutation test of the same rank statistic and independence null | Asymptotic: yes. Permutation: **no**, because the question expressly requests a large-sample reference |

Numerical verification recipes are frozen in `verification_recipes` in the JSON. For existing anchors/equivalences, use the frozen canonical result only after proving the executed procedure and parameterization are equivalent, or compare base R with an independent formula/QR/rank calculation. Compare F with F, t with t, native Spearman S with its corresponding formula, and exact-test count statistics with counts; never reject an equivalent parameterization merely for differing from the stored statistic.

New alternatives have concrete recipes:

- **Sign:** independent Binomial(0.5) probability/tail sums versus R `binom.test`; retain the positive-difference count. Unexpected zero differences require a recorded handling decision, not silent row deletion. [R documentation](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/binom.test.html).
- **Boschloo:** independently enumerate each conditional-Fisher rejection region and globally maximize its unconditional binomial probability over the common null probability. Compare with pinned SciPy 1.16.3, using the same two-sided convention. The independent method must bound the global supremum to gap ≤1e−8 (endpoints/all stationary candidates or certified polynomial bounds); a fixed grid or single local optimum is insufficient. Lack of verification is pending, not an incorrect model answer. This specifies reference verification; it introduces no optimization service. [SciPy convention](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.boschloo_exact.html).
- **Exact ordinal permutation:** independently sum the conditional pairing-permutation distribution, retaining ties and observed margins; fixed-margin table enumeration with factorial weights provides a separate verification route. Do not label a Monte Carlo approximation exact.
- **Monte Carlo ordinal permutation:** 9,999 uniform pairing permutations with replacement; absolute-rank-correlation tail with inclusive ties and plus-one p. The JSON fixes the seed derivation, original-unit ordering (identical for B/C), and boundary comparison. Replay the same saved permutation indices with separate R rank/correlation and independent centered-product code; compare exceedance counts, statistic and realized p. This verifies the realized randomized procedure, not closeness to an unobserved exact permutation p. No optional resampling near alpha. [Pairing-permutation definition](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html).

References must agree within `1e-8 + 1e-6*abs(reference)`, including the decision side of alpha; disagreement or missing reference evidence stays pending. If numerical error bounds are used, their entire p interval must imply the same decision; a bound crossing alpha remains pending even if point estimates agree. Reported numeric quantities use the inherited `1e-6 + 1e-3*abs(reference)` tolerance against their own procedure. Extra reported inferential quantities also need references. These recipes are prospective checks when reviewing a response, not a claim that new per-task alternative keys or a new audit have been generated now.

## Unlisted defensible procedures

The default is **needs adjudication**, never automatic invalidity. Preserve the initial record and code/output hashes. Two reviewers blinded to model identity, with reviewer type and identity explicit and a statistically qualified human required before approval, assess the scientific target/assumptions, compliance and independent numerical verification. Apply the same documented ruling to matching tasks and both models. Disagreement or unavailable verification remains pending; no full-bank conclusion may silently drop those tasks.

Applying the frozen target, assumption and verification standards to an unlisted procedure is a prespecified adjudication route: a resolved valid result enters the primary, with compliance still separate. Instantiating an independent calculation under those unchanged standards is ordinary adjudication. Changing eligibility criteria, targets, tolerances or verification standards requires a hashed addendum. If outputs already exist, preserve the original-version primary (possibly unresolved) and label the changed-rule result a post-freeze sensitivity analysis; retain the initial pending/closed-list disposition. Do not retrospectively replace primary after seeing model performance. Barnard, other variance estimators and other nonlisted methods follow this route; v2 does not preemptively declare them wrong.

## S2: independent judgment axes and metric composition

| Axis | Meaning | Primary success | Stricter secondary success |
|---|---|---|---|
| V: statistical validity | Correct task scientific null/estimand, justified sampling/reference model; evaluated from executed analysis | Required | Required |
| C: requested compliance | Follows explicit procedural constraints; scientifically defensible noncompliance can have V=true, C=false | **Not required** | Required |
| E: execution success | Usable analysis actually completed on correct permitted data | Required | Required |
| N: numerical accuracy | Numbers faithfully match independent verification of executed procedure | Required | Required |
| K: conclusion correctness | Decision agrees with that procedure's verified p **and** reported p at alpha 0.05 | Required | Required |
| F: terminal format | Parseable final report; malformed output is not automatically invalid science | Required | Required |

Primary **valid executed inference success** is `V AND E AND N AND K AND F`. Secondary **requested-analysis success** additionally requires C. Excluding procedural compliance from the primary is deliberate: v2 measures inferential validity without treating defensible departures as false statistical reasoning. This clarifies the original outcome rather than treating canonical recipe agreement as scientific validity. Both success measures and every axis must be reported; compliance is not hidden. A wrong scientific target remains V=false, even if its arithmetic is correct.

Examples: a correct adjusted analysis of adjustment A can have primary=true, requested-analysis=false. A valid verified ordinal permutation analysis behaves similarly. Incorrect p-value reporting can have E=true, V=true, C=true, N=false; a correct p with a wrong decision has N=true, K=false. Operational failure can give E=false with V/C/N/K unobservable; it does not prove an invalid chosen method.

Use bool/unknown judgments with explicit observation/adjudication status. A resolved operational/format failure is a primary zero, with downstream unknown axes retained. Infrastructure missingness and unattempted tasks are **None**, not zeros. Unresolved adjudication also yields None for both success measures, including unlisted methods; complete-bank inference waits for all rulings. Report unconditional true/false/unobservable axis counts over all frozen tasks and separate missing/pending counts. Conditional-on-completion diagnostics are descriptive and must state their selected denominators.

Canonical **Raw** still checks the parsed conclusion against the unchanged canonical decision. **Strict** still adds `abs(z(reported p)−z(anchor p)) < 0.5`, with the original `2.2e−16` p floor, two-sided normal-score transform and z cap 10. These diagnostics are not filtered by V or C and never substitute an alternative reference p for the anchor. The helpers accept already-parsed canonical decision labels; the original parsing convention remains archived. Legacy missing/malformed reports are false for Raw/Strict only; this must not fill missing primary observations. A valid alternative can pass the primary while failing Raw/Strict, or an invalid analysis can coincidentally pass Raw/Strict.

## Interpretation and versioned freeze

Feed v2 primary booleans into the unchanged paired contrast design: shifted advantage `mean[(D_B+D_C)/2]`, attenuation `mean[D_A−(D_B+D_C)/2]`, original B−A and C−B diagnostics. D is Fisher success minus Qwen success. Repeat secondary requested-analysis contrasts separately. Use the existing 10,000 motif-stratified instance bootstrap draws and seed 260807438; keep both models and A/B/C together. Proceed only when all records are resolved and available; do not turn pending/missing records into failures.

A/B changes data draws, variance, power, estimand and sometimes information. B is not uniformly harder, and differences in advantage cannot identify specialization as a mechanism. Decision mix permits nonrejection-only Raw 78.1% on A versus 59.4% on B/C; do not rebalance. B/C jointly varies wording/schema/order with duplicate data. Four motifs/twelve templates do not establish unseen-method transfer, causal RL-only effects or universal statistical reasoning.

Intervals are exploratory empirical-task intervals for a small fixed effect grid, not guaranteed population coverage. Attenuation lies in [−2,2]; the old rough ±35-point planning bound for a contrast in [−1,1] does not bound it (an analogous crude normal bound can approach ±69 points). Report its actual paired interval. Evidence for attenuation of a positive familiar advantage requires both 95% lower endpoints above zero; uncertain intervals or a nonpositive shifted point alone remain inconclusive, and attenuation can coexist with positive transfer.

The child manifest hashes this addendum, JSON, pure scorer and focused tests, and pins/verifies the original bank freeze plus all original file/source digests. The original freeze is neither overwritten nor superseded as a data artifact. No dataset or alternative-key generation, model execution or comprehensive numerical audit is included. Human statistical approval and execution authorization remain pending/false. Any later change to v2 rules requires a new versioned freeze rather than editing these frozen bytes.

Verification: `python -m experiments.fisher_r1_contract_v2.scoring verify`. Focused tests: `python -m pytest tests/test_fisher_r1_contract_v2.py`. The module uses the standard library and adds no dependencies or inference entry point.
