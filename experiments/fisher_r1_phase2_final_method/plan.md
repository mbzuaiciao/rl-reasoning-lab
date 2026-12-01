# Final bounded method qualification — recorded before calculations

Work exclusively in the dedicated Fisher-R1 worktree, branch
`codex/fisher-r1-final-method-qualification`, from main
`d3ae50be2cbf4e6bc7e8f504b3987a1ed2cd8176`. No applicable AGENTS.md was found
in the checkout or applicable parents. This plan is to be committed before
implementing or calculating the new method. PR #74's outcomes are known;
selection is therefore not independent of the research history. No numerical
choice below may be adjusted after the new results.

**One method only:** the stratified paired-difference t interval with
Welch–Satterthwaite effective degrees of freedom. It treats each paired binary
outcome difference as a scalar observation; it does not run an unpaired test
on the two checkpoints. This established independent-mean/variance-component
construction is chosen for its direct fixed-weight estimand, unbiased
within-stratum sample variances, and textbook degrees-of-freedom formula,
without an optimizer, marginal-correlation correction, resampling choice or
adjustable calibration coefficient. No other method will be evaluated.

**Authoritative references:** F. E. Satterthwaite (1946), *An Approximate
Distribution of Estimates of Variance Components*, Biometrics Bulletin 2,
110–114, [DOI](https://doi.org/10.2307/3002019),
[PubMed record](https://pubmed.ncbi.nlm.nih.gov/20287815/);
JCGM 100:2008, corrected 2010, Annex G.4 and G.6,
[official BIPM text](https://www.bipm.org/documents/20126/2071204/JCGM_100_2008_E.pdf).
The latter gives the variance-component effective-df formula and approximate
t coverage construction, not a special guarantee for binary outcomes.
The original publisher article was not accessible in this session; the
official JCGM mathematical specification and primary bibliographic record
were accessible. This application to six strata of ternary differences must
pass the empirical gates; it is not an exact binomial confidence interval.

**Assumptions:** independent datasets across and within the six fixed strata;
within-stratum identically distributed paired differences; dependence between
the two checkpoint outcomes inside a pair is unrestricted. Each stratum has
its own mean/variance; no common checkpoint effect or pooled stratum variance
is assumed. For the t approximation, sample means/estimated variances must
approximate the usual normal/variance-component construction sufficiently well.
The outcomes themselves are not assumed Gaussian. Sparse binary differences
may violate this approximation; that is a potential reason for NO-GO, not a
reason to add a correction after seeing results. Independence requires fresh
per-dataset contexts and no cross-task adaptation in a future experiment.

**Exact prescription:** preserve n_h=(32,16,16,32,16,16), N=128, w_h=n_h/N,
and d_hi=R_Fhi−R_Qhi in {−1,0,1}, where R=T AND C AND E AND N_numeric.
Let m_h be the sample mean and s_h² the sample variance with denominator
n_h−1. Set delta_hat=sum(w_h*m_h), v_h=w_h²*s_h²/n_h, V=sum(v_h), and
nu=V²/sum(v_h²/(n_h−1)). The two-sided interval at confidence 1−alpha is
delta_hat ± t_(nu,1−alpha/2)*sqrt(V), intersected with [−1,1]. Use the real
nu, without integer rounding, flooring, pseudo-counts or multiplicative
corrections. If V=0, t inference is undefined: return the whole parameter
range [−1,1], mark non-estimability and make no sign claim. This conservative
guard is fixed now and is not another inference method. Zero component
variances otherwise contribute zero; no stratum is removed or reweighted.

**Unchanged gates and experiment:** primary evidence-reliability endpoint and
128 paired datasets; 20-percentage-point planning deficit; 95% primary interval;
97.5% two-sided intervals for each of decision advantage and evidence deficit
for the joint claim, retaining Bonferroni simultaneous coverage control.
All 14 scenarios, four joint diagnostics, sample sizes, PCG64 seed 73012026,
50,000 repetitions per scenario, probability definitions and RNG draw order
are reused exactly from `../fisher_r1_phase2_qualification/plan.json` and its
existing count-drawing helpers. Do not execute the old method or compare
alternative interval results. Preserve the old joint `decision_ceiling` label
with its disclosed low-discordance/zero-advantage, non-ceiling parameters.

For **every** scenario, the Monte Carlo 95% Wilson lower coverage bound must
be at least 0.94 at nominal 0.95 and 0.965 at nominal 0.975. Primary negative-sign
power's Monte Carlo 95% Wilson lower bound must be at least 0.80 at
delta=−0.20 for q=0.2,0.5,0.65. q=1 remains adverse sensitivity, not an added
power gate. Joint power is diagnostic, not a newly imposed 80% gate. No
threshold, effect, stratum, sample size, method, simulation scenario or
replicate count can be tuned. Limited simulations cannot prove uniform
coverage; report their uncertainty and the stated screening tolerances.

**Numerical qualification:** independently compute this single method on
the existing eight paired-table profiles at both confidence levels using
Python count moments/SciPy t quantiles versus base R expanded individual
differences, `var`, and `qt` through existing WebR. Require estimate, variance,
df and endpoints to agree at 1e−10 absolute plus relative tolerance (both must
mark zero variance as non-estimable). Reuse existing CPU dependencies without
installing anything. Add narrow tests for sign reversal, fixed allocation,
invalid inputs, sparse/boundary tables and the non-estimability guard. Do not
regenerate old fixtures or the final bank and do not change old evidence.

**Missingness unchanged:** unknown/infrastructure/ambiguous cases stay unknown,
with logical full-N completion bounds and false-dominant conjunction. Never
drop them, fill them with zero, or substitute a complete-case standard error.
Any future confidence claim must hold for every admissible completion under
this method; otherwise withhold it. This task does not implement a new
completion optimizer. Human/expert availability and scientific review remain
separate gates, not supplied by numeric agreement or a passing simulation.

**Bound:** one implementation, the 16 R comparisons, the fixed 14+4 simulation
scenarios, narrow tests, report and PR. An implementation error may be fixed
and disclosed; inferential settings may not be tuned. If either gate fails,
stop and recommend reconsidering the experimental design, without another
method or sample-size increase. If both pass, recommend only the next
independent statistical/reviewer/protocol approval gate, not execution or
final-bank generation. Preserve Phase I and PR #71/#74. No model, final-bank,
GPU, cloud, paid compute or credit purchase. Stop for investigator review.
