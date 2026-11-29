# Fisher-R1 CPU dataset preparation

Date: 2026-11-29. Status: **96-task candidate frozen and CPU-validated; human statistical review pending; no model inference**.

This stage implements the CPU preparation authorized after [PR #34](https://github.com/mbzuaiciao/rl-reasoning-lab/pull/34), following the [research audit](fisher_r1_research_audit.md) and [pilot protocol](fisher_r1_pilot_protocol.md). It adds independently generated tasks, numerical references, scoring criteria and a pure outcome-analysis function. It preserves all existing experiments and their conclusions. No applicable `AGENTS.md` was found in the checkout, original applicable parent directories, or the isolated worktree's applicable parents.

No model weights were downloaded, no models were run, and no GPU, training or inference infrastructure was used or developed. Temporary CPU statistics dependencies and WebR were installed to calculate reference answers. The reference bridge executes this repository's fixed R script, not arbitrary model-generated code.

## Frozen artifacts

The [bank](../experiments/fisher_r1/bank_v1/) has 96 tasks, 32 underlying instances, four motifs and three variants per instance: A familiar, B structurally shifted, C rephrased B. There are eight instances per motif, four generated under its null and four under nonzero parameters. There are 14,720 CSV rows across the 96 tasks; B/C are dependent views, not separate independent datasets.

The [freeze manifest](../experiments/fisher_r1/bank_v1/freeze.json) has SHA-256:

```text
9f54bf7e8bf3fa8c0819dab279652df92dc761284092fcfcb8966e01b3d4eb76
```

It hashes 201 bank files (192 public inputs and nine private reference/metadata files; 657,926 bytes total before the manifest) and eight preparation/scoring sources, including the revised protocol. It does not hash itself; the digest above and the PR commit anchor that file. Verification rejects changed bytes, inventory or preparation sources. Generation refuses an existing output directory; reference and validation tools refuse to overwrite a frozen bank. This is a content freeze, not a claim that scientific review has occurred.

| Location | Purpose |
|---|---|
| [public/](../experiments/fisher_r1/bank_v1/public/) | 96 opaque task IDs; each has only a CSV and question |
| [private/tasks.json](../experiments/fisher_r1/bank_v1/private/tasks.json) | Motif, instance, A/B/C mapping, seed entropy, variable roles and C transformation |
| [private/generation.json](../experiments/fisher_r1/bank_v1/private/generation.json) | All distribution parameters, effect schedule, RNG and tolerances |
| [private/references.json](../experiments/fisher_r1/bank_v1/private/references.json) | Canonical R results, independent Python calculations, equivalent implementations and realized decisions |
| [private/validation.json](../experiments/fisher_r1/bank_v1/private/validation.json) | Numerical agreement, null calibration, diagnostics and decision counts |
| [private/r_runtime.json](../experiments/fisher_r1/bank_v1/private/r_runtime.json) | Node/WebR version, R Wasm digest, aggregate input digest and executed R-source digest |
| [private/human_review.csv](../experiments/fisher_r1/bank_v1/private/human_review.csv) | All 32 design reviews explicitly pending; no reviewer named |
| [scoring.json](../experiments/fisher_r1/scoring.json) | Frozen candidate validity/error axes, admissible implementation equivalences and analysis contrasts |

Only `public/` may be visible to a model in a separately authorized future stage. The current directory separation does not enforce runtime isolation: future execution must exclude keys, source, tests, docs and metadata from its readable filesystem. The [reproduction instructions](../experiments/fisher_r1/README.md) explain dependency pins, commands and immutable review/versioning.

## Data-generating processes and reference assumptions

All questions were independently written for this bank; no upstream generator, P-Bench table, teacher trajectory or model-generated question was reused. Master seed `260807437` feeds NumPy PCG64 through `SeedSequence([master, motif_index, instance_index, stream])`. A and B have separate streams 0 and 1; C reuses B without drawing. Stream 2 is reserved for null calibration; a distinct `[master,99,0,3]` stream permutes public task IDs. No draw was selected or replaced based on a p-value.

| Motif | A construction and anchor | B/C construction and anchor | Assumption checks / limits |
|---|---|---|---|
| Continuous | 80 independent observations per arm; Gaussian SD 1 versus 2; Welch test of mean difference | 80 pairs; Gaussian shared intercept SD 1.5 and independent noise SD 1/1.25; paired t on after−before | Independence and Gaussian differences follow from the explicit DGP; observed completeness, unit IDs and numerical results checked. Welch uses fractional Satterthwaite df and needs calibration. |
| Binary | 80 independent Bernoulli observations per arm; probabilities 0.14−delta/2 and 0.14+delta/2; two-sided Fisher exact | 80 IID pairs with joint probabilities (00,01,10,11)=(0.80,0.06+delta/2,0.06−delta/2,0.08); exact conditional McNemar | Binary support and cell counts checked. Fisher conditions on margins; McNemar on discordant count. No chi-square approximation is assumed safe for sparse transitions. |
| Adjustment | 240 units; randomized exposure independent of Gaussian baseline/noise; unadjusted marginal coefficient | 240 units; exposure probability logistic(0.9 baseline), outcome additive in exposure and baseline with IID Gaussian residuals; adjusted coefficient | Both arms, complete data, full-rank design and condition number checked. Conditional Gaussian errors justify coefficient t / nested F. The target is association, not a causal effect. |
| Association | 160 IID bivariate Gaussian pairs; Pearson correlation | 160 ordinal pairs from the same latent-correlation family, cut at −0.7,0,0.7; average-rank Spearman with asymptotic t reference | Categories and ties retained; independence is the null within this monotone copula family. A generic zero rank correlation is not equivalent to independence outside it. |

Parameters are fixed before validation: continuous nonnull shifts 0.3/0.45/0.6/0.75; binary delta 0.04/0.06/0.08/0.10; adjustment coefficients and latent association correlations 0.2/0.3/0.4/0.5. These scales are not equated effect sizes across motifs. In ordinal tasks the latent correlation parameter is not the observed population midrank correlation.

C reverses B's rows and column order, and replaces names through a frozen reversible map. Every transformed value is checked against B; reference p-values agree within validation tolerance. Thus B/C measures wording/schema sensitivity, while A/B changes a documented bundle of design, target and sometimes data distribution. It is not a one-feature causal intervention or a difficulty-matched comparison. Normality and independence are justified by the simulation mechanism, not “proven” by nonsignificant diagnostic tests on each sample. A human must still assess whether each written question faithfully communicates that mechanism and target.

## CPU numerical validation

System R was absent. The cross-check used pinned **WebR 0.6.1**, running base R/stats **4.6.0** on CPU in Node, alongside Python 3.13.12, NumPy 2.2.6 and SciPy 1.16.3. The official [WebR documentation](https://docs.r-wasm.org/webr/latest/downloading.html) describes loading the local R WebAssembly binaries under Node. No native-system-R execution is claimed. Runtime/version/input/source hashes are recorded.

All 96 R p-values, estimates, stored statistics and available df agree with independent Python formulas within `1e-8 + 1e-6*abs(reference)`. Maximum R/Python p difference is **1.8318679906315083e−14**. Additional Python library or nested-model checks and equivalent R calculations also agree. Decisions come from realized reference p-values, never the generating null/nonzero label.

Exact/conditional guarantees were checked against the DGP for paired t, Fisher exact, conditional McNemar, Gaussian regression t/F and Pearson. For the two approximate designs, the prescribed independent 10,000-draw null calibration yielded:

| Procedure | False rejections | Rate | Two-sided 95% Clopper–Pearson interval | Required upper bound ≤0.06 |
|---|---:|---:|---|---|
| Welch | 504/10,000 | 0.0504 | [0.046194, 0.054871] | Pass |
| Ordinal average-rank Spearman t | 472/10,000 | 0.0472 | [0.043126, 0.051540] | Pass |

Calibration applies to these fixed null constructions, not every possible distribution. It uses separate random streams and the same numerical formula cross-checked against R; it is not an independent validation of all statistical assumptions. R's [correlation documentation](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/cor.test.html) specifies the Spearman t approximation when `exact=FALSE`; [Fisher's documentation](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/fisher.test.html) defines probability-ordered two-sided tails. Exact McNemar is computed through the conditional [binomial test](https://stat.ethz.ch/R-manual/R-devel/library/stats/html/binom.test.html). Stored correlation statistics use their t-equivalent, rather than R's native Spearman S field.

Realized rejection counts, out of eight tasks in each cell:

| Motif | A | B | C |
|---|---:|---:|---:|
| Continuous | 1 | 4 | 4 |
| Binary | 0 | 2 | 2 |
| Adjustment | 2 | 4 | 4 |
| Association | 4 | 3 | 3 |

The all-nonrejection binary-A cell is a material imbalance: a constant nonrejection answer scores perfectly on its Raw decision diagnostic. Do not redraw it to improve balance. The unconditional valid-execution endpoint demands an appropriate executed analysis and faithful numerical report; report Raw/Strict separately. Familiar/shifted differences may reflect baseline difficulty, power and decision mix as well as inferential adaptation. Human review must decide whether this candidate is sufficiently diagnostic; any redesign requires a versioned amendment before model outputs.

## Alternatives, errors and required human judgments

The computationally validated equivalents include paired versus one-sample difference t, coefficient t versus nested one-df F, Pearson versus simple-slope t, Spearman versus t on average ranks, Fisher table reversals, and McNemar's equivalent binomial-tail calculation. They are not distinct scientific discoveries or an exhaustive whitelist of legitimate methods. Some reference statistics differ by parameterization (t versus F); judge the declared procedure and recompute its output rather than requiring a method-name match or the anchor's statistic representation.

Human statistical review is outstanding for **all 32 designs and 96 questions**, including:

- alignment of written estimand/null, DGP assumptions, variable roles and canonical analysis;
- the ordinal independence/monotone alternative and average-rank target under ties;
- marginal versus adjusted targets, including defensible adjustments to randomized analyses;
- alternative exact unconditional binary procedures and permutation rank tests, whose numerical keys are not implemented in this minimal release;
- whether robust/asymptotic alternatives need additional calibration and admissibility rules;
- effects of explicit design cues, unequal A/B difficulty and decision imbalance on interpretability.

An unlisted defensible analysis receives **needs adjudication**, not an automatic method-selection error. The candidate is therefore frozen for review, with `inference_authorized=false`, and must not be called an expert-approved final benchmark. A separate signed review can attest to this exact digest; changes to questions, keys or scoring require a new freeze/version.

The scoring schema distinguishes method/estimand-selection errors, execution failures, incorrect numeric reports, wrong conclusions and output-format failures. Operational failures can obscure method validity, which remains unknown rather than assumed correct. Infrastructure missingness and unattempted tasks are missing, not model errors. `fisher_r1_analysis.py` only combines future human-coded judgments and computes contrasts; it does not automatically judge statistical methods from a method name or run any model.

## Attenuation, uncertainty and interpretation

Let D_iv = success(Fisher,i,v) − success(Qwen,i,v), using unconditional valid executed inference. Retain the approved primary shifted advantage `mean_i[(D_iB+D_iC)/2]` and the original secondary `mean_i[D_iB−D_iA]`. Add the explicit attenuation contrast:

```text
attenuation = mean_i[D_iA − (D_iB + D_iC)/2]
```

The pure analysis helper jointly resamples both models and A/B/C within each of the 32 instances, stratified within four fixed motifs, with 10,000 replicates and seed `260807438`. It reports motif effects and paired percentile intervals. It requires the complete adjudicated bank for full-bank conclusions; no missing-row deletion or significance-triggered expansion is allowed. Existing generic 1D bootstrap utilities do not preserve this fixed-stratum structure, so they were not modified or misapplied.

Evidence of attenuation of a positive familiar advantage requires the interaction's 95% interval above zero **and** evidence of a positive familiar advantage. Attenuation may coexist with positive transfer. A nonpositive shifted point estimate, a wide interval, or an interval including zero alone does **not** establish specialization. A negative shifted interval describes a deficit on this bank; even clear attenuation does not isolate RL from SFT, disentangle all task-difficulty changes, or prove universal distributional specialization. The protocol's earlier point-estimate-based wording was corrected accordingly.

## Checks and stopping state

Eight focused CPU tests pass: byte-identical generation; hidden/private metadata separation; exact B/C reversal; R/Python/equivalent-reference agreement; realized-p decisions; preserved null calibration; content/source tamper detection; pending-review gates; paired and confounder probes; separate execution/method/numeric/conclusion judgments; missingness; and synthetic-outcome attenuation contracts. The synthetic outcome vectors used by tests are unit-test fixtures, not model results. The tests run in the isolated pinned CPU environment; the default repository environment skips this optional test module if SciPy is unavailable or NumPy is incompatible, without changing existing dependency requirements. Ruff checks/format checks and Node syntax checks pass. No existing experiment implementation was changed.

Stop at this PR. Human statistical review, historical backbone provenance, full training-method overlap, and inference environment isolation remain unresolved. No weight download, inference smoke test, GPU allocation, model training or infrastructure work is authorized by this CPU dataset preparation.
