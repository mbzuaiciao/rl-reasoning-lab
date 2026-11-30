# Statistical verifier qualification

November 30, 2026 · [Issue #47](https://github.com/mbzuaiciao/rl-reasoning-lab/issues/47) · [PR #48](https://github.com/mbzuaiciao/rl-reasoning-lab/pull/48).

**PASS for the tested CPU verifier contract and 13 constructed numerical fixtures. Stop for investigator review.** This is technical qualification, not evidence about model capability, RL effects, Gaussian calibration on arbitrary data, or training feasibility. No production tasks, models, inference, trainer installation, training or GPU resources were used.

## Approved contract and implementation

The investigator resolved the [initial blocker](statistical_verifier_qualification_blocked.md) in this chat, approving the proposed D/E/F separation and illustrative scoring table. Correct required evidence plus an extra JSON field has E=1, F=0. Evidence credit is independent of decision correctness and completeness of the six-field schema. Strict, unambiguous whole-response JSON is required. Explicit truncation forces F=0; D/E are scored from the actual text if it independently forms a complete valid object, otherwise both fail.

These decisions were recorded in [contract v1.0.0](../experiments/statistical_verifier/contract.json), commit [`faefa67`](https://github.com/mbzuaiciao/rl-reasoning-lab/commit/faefa67), **before implementation**. Its “qualification pending” status records that point in time; this report supplies the subsequent qualification outcome without rewriting that approval record.

[verifier.py](../experiments/statistical_verifier/verifier.py) contains only sufficient-statistic formulas, input validation, strict parsing and scoring. [qualify.py](../experiments/statistical_verifier/qualify.py) checks coverage/provenance and compares those formulas with independent R output. The optional CPU requirements are isolated beside the verifier; no training dependency or repository-wide dependency change was introduced.

Inputs declare either independent Gaussian groups with equal population variance, or iid Gaussian pairs. Population assumptions are declarations, not conclusions inferred from sample statistics. Pooled samples need integer n≥2 and positive finite sample SDs; paired samples need equal n≥3, positive finite SDs and −1<correlation<1. With n=2, an empirical paired covariance cannot be nonsingular. Means must be finite; booleans, absent/invalid correlations, inappropriate independent-design correlations and nonfinite/degenerate derived values are rejected. Unequal realized SDs do not invalidate the equal-population-variance assumption.

Effect is X minus Y. Pooled SE uses the weighted pooled sample variance and df=nx+ny−2; paired SE retains covariance and df=n−1. The paired variance uses the equivalent stable expression `(sx−sy)² + 2*(1−rho)*sx*sy`. The two-sided tail uses SciPy's Student t survival function; strict unrounded p<.05 defines rejection. References use the supplied displayed sufficient statistics, never hidden raw-data summaries or generating labels.

| Quantity | Implemented rule |
|---|---|
| Whole-response gate | One JSON object; surrounding JSON whitespace allowed. No extraction/repair. Duplicate keys anywhere, malformed JSON and nonfinite literals fail all axes, including duplicates/nonfinite literals inside extra fields. |
| D / R_B | Only the valid decision enum's equality to the reference decision; wrong/missing evidence and extra fields do not remove credit. |
| E | Correct test enum and four individually matching required numbers; decision presence/type/correctness and extras do not gate E. Extra claims are outside this metric. |
| F | Exactly six fields with valid enum/types and fixed lexical precision; reference correctness is irrelevant. Explicit truncation makes F=0. |
| Numerical agreement | Effect, SE and statistic: exactly four decimal places; p: six. Scientific notation must preserve the equivalent decimal place. Absolute tolerance is half the fixed last unit +1e−8; no relative tolerance or self-selected precision. |
| Joint outcomes | J=D×E, U=D×(1−E), plus the four D/E cells and individual evidence-field checks. Missing responses enter cell 00. |
| p/decision consistency | Compare the returned p with the returned decision at strict .05; null when unavailable/invalid/outside [0,1]. It does not gate D/E. |

JSON numbers are retained as decimals so lexical zeros and exponent precision survive parsing; strings, booleans and nulls are not numerical evidence. Finite negative SE/out-of-range p can be lexically well formatted (F=1) while being numerically wrong (E=0). A large finite decimal exponent in an extra field is not a nonfinite literal. The reward and evaluation functions have separate decision-check paths; tests assert explicit expected evaluation axes rather than using the reward as an evidence oracle.

## Independent R qualification

Native `Rscript` was absent; an **already installed WebR 0.6.1** executed actual base R **4.6.0 (2026-04-24)** on CPU/WebAssembly. No replacement t formula or new runtime installation was used. [reference.R](../experiments/statistical_verifier/reference.R) reads only constructed raw vectors and calls `stats::t.test(x,y,paired=...,var.equal=...)`; it does not import the Python formulas or parser. The [bridge](../experiments/statistical_verifier/run_r.mjs) provides those vectors and records source/input/output/runtime hashes, including the R WASM digest. No Python reference results are passed to R.

The [13 fixtures](../experiments/statistical_verifier/fixtures.json) are explicit small vectors, without random draws: n=2/3/4/12, unequal independent sizes/SDs, both effect signs, zero effects, offsets/scales and positive/negative paired correlations. They are arithmetic qualification fixtures, not sampled Gaussian experimental tasks or a production bank. Basic vectors are `(-1,0,1)`, `±sqrt(1/2)`, orthogonal centered four-vectors `u=(-1,-1,1,1)`, `v=(-1,1,-1,1)`, and the centered sequence −5.5,…,5.5 with stated offsets/scales. Full raw values and displayed summaries are committed. Boundary effects were constructed once for p=.05±1e−7; this is not a sweep.

Every raw-data R mean, sample SD and paired correlation was checked against its displayed reference input, as were sample sizes. Finite decimal/binary64 representation introduces minute discrepancies, so correspondence is checked with the required 1e−8 absolute gate, rather than assuming exact raw/summary identity. All effect, SE, t, df and p comparisons, and every decision, pass. R's table serialization retains approximately 15 significant digits; observed errors include that serialization.

| Gate | Observed result |
|---|---|
| Input correspondence, all 13 | Maximum absolute difference **7.11e−15** |
| Effect/SE/t/df/p, all 13 | Maximum absolute difference **3.56e−13**, below 1e−8 |
| Reference decisions | **13/13** agree |
| Hand check, zero effect | SE=1, t=0, df=2, p=1 |
| Nonzero analytic df=2 check | SE=1, t=2, p=`1−2/sqrt(6)` = .183503419072274 |
| Covariance control | Paired p=.0087544123590244 rejects; ignoring pairing gives pooled p=.544641505473255 and fails to reject |
| Below / above alpha | Reference p=.0499999 rejects; .0500001 fails to reject; both display .050000 |

[comparison.json](../experiments/statistical_verifier/qualification/comparison.json) retains every per-fixture error and reference; [R results](../experiments/statistical_verifier/qualification/r_reference.tsv), [version](../experiments/statistical_verifier/qualification/r_version.txt) and [runtime provenance](../experiments/statistical_verifier/qualification/runtime.json) retain the independent calculation evidence. A hash mismatch, missing fixture, numerical error above tolerance or disagreeing decision raises a blocking error, not a failed model response. No disagreements remain in this tested set.

## Boundary and adversarial verification

[Focused tests](../tests/test_statistical_verifier.py) cover the approved scoring table; correct binary guesses; wrong method with correct p; reversed sign; ignored pairing; wrong SE/t/p; copied unrelated answers; correct decision with faulty evidence; correct evidence with wrong/missing/invalid decision; missing evidence/output; extra fields/prose; nested and Unicode-escaped duplicate keys; malformed/trailing/multiple JSON values; nonfinite literals; wrong numerical types; precision/exponent rules; rounding-cell edges including the 1e−8 slack; null consistency and contradictions between reported p and decision. Complete JSON marked truncated preserves D/E and fails F; incomplete JSON fails all axes. No answer repair occurs.

The below-alpha case illustrates the intended distinction: its correct `reject` decision and rounded p=.050000 earn D=E=1 while reported-p consistency is false. Equality at .05 fails to reject. R_B remains D regardless of those evidence/consistency outcomes. Independent expected-axis assertions and tests that forbid reward-to-evaluation/evaluation-to-reward calls guard against collapsing evaluation into reward credit.

## Reproduction, checks and limits

Use a CPU environment with the committed `requirements-cpu.txt`, pytest and Ruff. The qualification reused cached Python 3.13.12, NumPy 2.2.6 and SciPy 1.16.3; it installed nothing. From the repository root:

```sh
python -m experiments.statistical_verifier.qualify experiments/statistical_verifier/qualification
python -m pytest tests/test_statistical_verifier.py -q
ruff check experiments/statistical_verifier tests/test_statistical_verifier.py
ruff format --check experiments/statistical_verifier tests/test_statistical_verifier.py
```

To independently repeat R execution, use an installed WebR **0.6.1** module and a new output directory; the bridge refuses to overwrite an existing directory:

```sh
node experiments/statistical_verifier/run_r.mjs /absolute/path/to/webr/dist/webr.mjs /tmp/new-issue47-r-run
python -m experiments.statistical_verifier.qualify /tmp/new-issue47-r-run
```

Rechecking committed R results verifies arithmetic/provenance against retained outputs, not a fresh execution of R. Only the second route reruns R. Neither command creates production tasks or runs response code.

Validation completed: **87 focused CPU tests pass**; Ruff lint and formatting pass on the new Python files; the R bridge passes Node syntax checking; retained comparison JSON reproduces exactly, including source/contract hashes. Both reports render and their relative links resolve. The existing frontend's 11 tests, zero-diagnostic Astro check and 29-page build pass; no frontend source/routing changes were made. The full research test suite was not run because it includes unrelated dataset generation/calibration.

Qualification is limited to this small constructed domain and recorded runtime. Gaussian assumptions, type-I calibration on arbitrary data, platform equivalence, extreme numerical ranges, parser behavior beyond tested cases and any model's ability remain unestablished. JSON parsing uses the standard library; this is not a hardened unbounded-input service. Floating-point overflow/underflow or degenerate derived values reject the task rather than create a reward label. Do not extrapolate the finite-fixture pass to unrestricted inputs or proceed to training automatically.

No applicable repository/ancestor `AGENTS.md` was found; the current host instruction file was read and empty. Historical research artifacts and the original checkout remain unchanged. The earlier blocker report is retained as history, with this report recording its resolution. The included Codex allowance is not exposed to these tools; no exhaustion signal or paid-credit purchase/top-up occurred. **Stop after qualification for investigator review.**
