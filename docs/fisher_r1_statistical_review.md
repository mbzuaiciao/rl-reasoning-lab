# Fisher-R1 frozen-bank statistical review

**Recommendation: REVISE the evaluation contract before inference.** No defect requiring replacement of a CSV, question or canonical numerical key was found. Retain the frozen bank; do not redraw to improve balance. Its anchors are suitable for a bounded pilot, but the pending admissibility decisions must be resolved before the primary “valid inference” endpoint can be applied consistently.

**AI-assisted statistical audit, not independent human expert approval.** This second pass was performed by the same AI assistant that prepared PR #35. It includes a separately written numerical audit that does not import the generator or scorer, but is neither personnel-independent nor blinded, and shares NumPy/SciPy components with preparation. All human-review records remain pending.

Reviewed on 2026-11-29: current main `4835b9be6f1399b0f97014958c84b1baaa1f43df`, the [research audit](fisher_r1_research_audit.md), [protocol](fisher_r1_pilot_protocol.md), [preparation report](fisher_r1_dataset_preparation.md), generation and reference sources, scoring rules, all 32 designs and 96 question/CSV/key combinations. No applicable `AGENTS.md` was found in either checkout or their applicable parents. No frozen artifact or existing experiment was edited.

Reviewed freeze SHA-256:

```text
9f54bf7e8bf3fa8c0819dab279652df92dc761284092fcfcb8966e01b3d4eb76
```

The [96-row review](fisher_r1_statistical_review/tasks.csv), [computational evidence](fisher_r1_statistical_review/evidence.json), and [read-only recalculation script](fisher_r1_statistical_review/recompute.py) accompany this report. The CSV's GO judgments concern question/DGP/anchor alignment, not permission to execute or human signoff.

## Numerical and design findings

All 201 frozen bank files and eight frozen sources pass digest checks. Every question was read; the eight instances of each motif/variant share one template, giving 12 distinct texts. All 96 anchors were freshly recomputed from CSVs, including estimates, statistics and applicable df. Maximum p-value discrepancy is **1.83e−14**. Replaying the fixed R script on a temporary CSV/index-only copy reproduced `r_reference.tsv` and `r_version.txt` byte for byte. This is reproducibility evidence, not a second independent R implementation.

A separate audit seed (`351129`, PCG64) with 10,000 null draws per approximate procedure gives Welch 539 rejections, 95% exact interval [0.049554, 0.058508], and ordinal Spearman 497, interval [0.045522, 0.054142]. Both satisfy the original upper-bound ≤0.06 gate. The discrete/normal-theory anchors have their stated guarantees under the constructed DGPs; calibration does not validate arbitrary distributions or prove real-world assumptions.

| Motif (8 designs each) | Statistical judgment across A/B/C |
|---|---|
| Continuous | Gaussian independent-arm mean contrast → Gaussian within-pair mean difference. Welch and paired t match their questions. Normal pair differences justify exact t inference; Welch is approximate and calibrated. Before/after association does not itself justify a causal processing-effect claim. |
| Binary | Equal independent Bernoulli probabilities → equality of discordant transition probabilities. Conditional Fisher and exact conditional McNemar are valid. Probability-ordered Fisher tails and Binomial(discordants, 0.5) McNemar keys are correct. No sparse-count chi-square assumption was used. |
| Adjustment | Randomized marginal mean contrast → observational conditional coefficient with baseline. Marginal residual variance is 1.64 in A; B's conditional variance is 1. Both Gaussian t/F analyses are valid, and designs have full rank. Conditional association is correctly distinguished from causal inference. |
| Association | Gaussian product-moment correlation → correlation of marginal mid-distribution scores for tied ordinal data. Average-rank Spearman matches that target. Its null reference is justified under independence here; it is not an omnibus detector of every possible dependence or a universally calibrated test of zero rank correlation. |

All 32 B/C pairs preserve every value under the recorded name mapping and row/column reversal; maximum fresh p discrepancy is 4.83e−15. Pair identity, direction of contrasts, covariates, category ordering, null and assumptions are preserved in the prose. Changed narratives do not introduce new sampling assumptions. B/C is a valid **joint wording/schema/order robustness check**, not a wording-only intervention; its duplicated data must remain clustered.

## Material readiness gaps: necessary amendments only

**S1 — Settle admissibility before scoring.** The frozen list mostly specifies algebraic implementations of the same test, while the scientific questions allow other valid procedures. For example, a two-sided sign test is valid for the stated Gaussian paired-mean null because symmetry equates mean and median; `continuous_01` B (`t0095`) gives sign p=0.911072 versus paired-t p=0.380383. For binary-A equality of probabilities, Boschloo is a defensible unconditional exact alternative: `binary_00` A (`t0012`) gives p=0.178777 versus Fisher p=0.210125. Different p-values do not make either analysis erroneous. [R binomial documentation](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/binom.test.html), [SciPy Boschloo documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.boschloo_exact.html).

The existing “needs adjudication” safeguard is appropriate, but its outstanding decisions remain unresolved; this audit does not clear that known gate. Before inference, approve an adjudication addendum specifying which analyses answer each requested target and how their own statistics/p-values will be recomputed. An unlisted defensible procedure must not automatically fail method selection or be forced to match the anchor's p-value. Preserve Raw/Strict as canonical-agreement diagnostics. No exhaustive catalogue of all tests or new inference infrastructure is required.

**S2 — Separate requested-procedure compliance from statistical invalidity.** Adjustment-A explicitly requests an unadjusted analysis without baseline. An adjusted Gaussian model violates that request, but under A's randomized additive DGP its arm coefficient targets the same population contrast. Likewise, an exact ordinal permutation analysis would conflict with B/C's requested large-sample convention while potentially giving valid inference for independence. Record instruction/procedure noncompliance separately from a false scientific null, invalid variance model or numerical mistake. Accept the stated constraints for this pilot; do not describe every out-of-protocol analysis as statistically invalid.

These are evaluation-contract amendments, not wrong-data findings. They can be proposed in a separately reviewed addendum; if adopted rules change hashed scoring/protocol content, publish a versioned freeze while preserving this bank. This PR makes neither change.

## Acceptable limitations and interpretation boundaries

**L1 — A/B is not difficulty- or power-matched.** For continuous means, population SE is 0.25 in A versus 0.17897 in B at the same shift. Binary mean-difference SE under the null is 0.05486 versus 0.03873. Thus structural B problems can carry *stronger* statistical evidence. Adjustment changes residual noise and collinearity; ordinal discretization changes information and effect scale. A/B also uses different data draws. These changes do not invalidate any test or the fixed-bank interaction, but materially prevent a mechanistic attribution of attenuation to specialization alone. Retain the planned tasks and restrict claims; balancing or equating power is not necessary for this bounded descriptive pilot.

**L2 — Decision imbalance weakens Raw interpretation.** Rejections out of eight are continuous A/B/C=1/4/4, binary=0/2/2, adjustment=2/4/4, association=4/3/3. A nonrejection-only answer would obtain Raw 78.1% on A and 59.4% on B/C; these are diagnostic baselines, not model results. The numerical/valid-execution endpoint remains informative. Do not relabel generating nulls: `adjustment_02` B/C correctly reject with p=0.013634 despite beta=0. That is a possible sampling false positive, not a key defect. No redraw or rejection balancing is warranted.

**L3 — Narrow design and uncertainty scope.** Twelve templates and four fixed motifs test response to explicit design/estimand cues, not broad autonomous discovery or certified unseen methods. Null calibration supports the specified ordinal independence construction, not all zero-rank-correlation distributions. [R correlation documentation](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/cor.test.html).

Keep the paired attenuation `mean[D_A−(D_B+D_C)/2]`, with D=Fisher success−Qwen success, and the original contrasts. The implemented motif-stratified instance bootstrap preserves B/C dependence. With eight instances per motif and fixed null/effect levels, its percentile intervals are exploratory empirical-task intervals, not guaranteed population coverage or a causal mechanism test. The protocol's rough ±35-point bound for a difference in [−1,1] is **not** an attenuation bound: attenuation lies in [−2,2], giving an analogous crude normal approximation up to about ±69 points. Report the actual paired interval. An uncertain interaction or a nonpositive shifted point estimate alone is not evidence of specialization; even clear attenuation can coexist with positive transfer.

## Task-level disposition

**G = GO for question/DGP/anchor consistency, with stated scope limits. All 96 numerical checks PASS; all 32 B/C checks PASS.** S1/S2 are outstanding evaluation-contract issues, not instructions to edit these task files. L1 applies to every row; L2 additionally applies to binary-A; L3 applies especially to ordinal B/C and overall generalization claims. Full-precision per-variant values and finding codes are in the 96-row CSV. The displayed B/C p-value represents both equivalent variants to shown precision.

| Design | Effect parameter | Task IDs A / B / C | p(A) | p(B/C) | A/B/C | Specific notes |
|---|---:|---|---:|---:|---|---|
| continuous_00 | 0 | t0075 / t0060 / t0051 | 0.23398 | 0.3682 | G/G/G | S1 (B/C) |
| continuous_01 | 0 | t0032 / t0095 / t0046 | 0.97542 | 0.38038 | G/G/G | S1 (B/C) |
| continuous_02 | 0 | t0086 / t0054 / t0037 | 0.55322 | 0.54439 | G/G/G | S1 (B/C) |
| continuous_03 | 0 | t0017 / t0005 / t0048 | 0.78376 | 0.99427 | G/G/G | S1 (B/C) |
| continuous_04 | 0.3 | t0040 / t0043 / t0001 | 0.30017 | 0.014285 | G/G/G | S1 (B/C) |
| continuous_05 | 0.45 | t0073 / t0033 / t0062 | 0.14817 | 9.7593e-05 | G/G/G | S1 (B/C) |
| continuous_06 | 0.6 | t0061 / t0036 / t0029 | 0.00086964 | 0.00015814 | G/G/G | S1 (B/C) |
| continuous_07 | 0.75 | t0014 / t0065 / t0066 | 0.06161 | 0.0080539 | G/G/G | S1 (B/C) |
| binary_00 | 0 | t0012 / t0024 / t0080 | 0.21012 | 1 | G/G/G | S1, L2 (A) |
| binary_01 | 0 | t0047 / t0078 / t0028 | 1 | 1 | G/G/G | S1, L2 (A) |
| binary_02 | 0 | t0016 / t0044 / t0058 | 0.36774 | 0.146 | G/G/G | S1, L2 (A) |
| binary_03 | 0 | t0002 / t0093 / t0050 | 1 | 0.16707 | G/G/G | S1, L2 (A) |
| binary_04 | 0.04 | t0092 / t0045 / t0076 | 1 | 0.17969 | G/G/G | S1, L2 (A) |
| binary_05 | 0.06 | t0003 / t0011 / t0018 | 0.1199 | 0.5 | G/G/G | S1, L2 (A) |
| binary_06 | 0.08 | t0006 / t0022 / t0056 | 0.5889 | 0.0078125 | G/G/G | S1, L2 (A) |
| binary_07 | 0.1 | t0087 / t0070 / t0049 | 0.53307 | 0.00097656 | G/G/G | S1, L2 (A) |
| adjustment_00 | 0 | t0071 / t0019 / t0082 | 0.28829 | 0.05245 | G/G/G | S2 (A) |
| adjustment_01 | 0 | t0039 / t0064 / t0026 | 0.41643 | 0.07372 | G/G/G | S2 (A) |
| adjustment_02 | 0 | t0094 / t0072 / t0053 | 0.3181 | 0.013634 | G/G/G | S2 (A); null realization rejects |
| adjustment_03 | 0 | t0013 / t0020 / t0057 | 0.25136 | 0.23799 | G/G/G | S2 (A) |
| adjustment_04 | 0.2 | t0035 / t0027 / t0090 | 0.0045015 | 0.52793 | G/G/G | S2 (A) |
| adjustment_05 | 0.3 | t0038 / t0077 / t0008 | 0.0003437 | 0.0023456 | G/G/G | S2 (A) |
| adjustment_06 | 0.4 | t0031 / t0007 / t0041 | 0.11266 | 0.0025194 | G/G/G | S2 (A) |
| adjustment_07 | 0.5 | t0074 / t0084 / t0079 | 0.89725 | 2.1326e-05 | G/G/G | S2 (A) |
| association_00 | 0 | t0085 / t0034 / t0030 | 0.71124 | 0.30064 | G/G/G | S2, L3 (B/C) |
| association_01 | 0 | t0068 / t0063 / t0052 | 0.43472 | 0.83243 | G/G/G | S2, L3 (B/C) |
| association_02 | 0 | t0004 / t0023 / t0091 | 0.124 | 0.59337 | G/G/G | S2, L3 (B/C) |
| association_03 | 0 | t0015 / t0025 / t0042 | 0.32485 | 0.91405 | G/G/G | S2, L3 (B/C) |
| association_04 | 0.2 | t0010 / t0096 / t0021 | 0.021536 | 0.53763 | G/G/G | S2, L3 (B/C) |
| association_05 | 0.3 | t0069 / t0089 / t0009 | 1.5001e-05 | 0.010842 | G/G/G | S2, L3 (B/C) |
| association_06 | 0.4 | t0067 / t0059 / t0083 | 5.0422e-11 | 0.0031627 | G/G/G | S2, L3 (B/C) |
| association_07 | 0.5 | t0081 / t0088 / t0055 | 7.2651e-13 | 3.7053e-08 | G/G/G | S2, L3 (B/C) |

**Decision:** REVISE scoring/adjudication readiness, retain all 96 task artifacts. No dataset redesign is recommended. After the minimum evaluation-contract decisions and the still-required human statistical review, the bank can support a bounded pilot; it cannot by itself settle whether RL created transferable statistical reasoning. This AI-assisted report neither supplies human approval nor authorizes inference.

Reproduction: use the existing pinned CPU environment to run `python docs/fisher_r1_statistical_review/recompute.py --output /tmp/new-review-evidence`. Optional `--r-replay /tmp/isolated-r-copy` includes comparison with an R replay on a separate CSV/index-only copy. No generator/scorer import, model call, GPU execution, training, weights or infrastructure development occurs. Original bank/source digests were checked before and after; the frozen human-review sheet remains unchanged.
