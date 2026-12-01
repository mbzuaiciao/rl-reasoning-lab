# Baseline response retrospective

November 30, 2026 · [Issue #55](https://github.com/mbzuaiciao/rl-reasoning-lab/issues/55) · merged PR #54, main `91d0066`.

**Recommendation: discontinue this Qwen2.5-1.5B-Instruct configuration for the proposed RL experiment.** Removing fences reveals some correct decisions, but neither usable supporting evidence nor adequate schema compliance. This is a baseline-readiness finding. The separate first-backward autograd failure remains closed and unrepaired; no RL effect is identified.

## Corpus and permitted sensitivity

Only the [48 retained responses](../experiments/outcome_probe/retry/receipts/remote/probe-output/probe.json) are analyzed: 32 diagnostic outputs from d09–d16 and 16 first-batch outputs from d01–d04. There were **zero successful updates**. The four rollouts per task are repeated samples, not independent tasks; there are only **12 observed development tasks**. Diagnostic and training-designated generation also used different seeds/batch sizes. These selected, authored cases support no formal population inference or model-ranking claim.

The plan was 64 responses. Training cases d05–d08 contribute **16 missing responses**, not wrong answers or extra observed samples. No truncations occurred. Historical texts, hashes, references, scoring contract and official results remain unchanged.

The sole supplementary transformation removes one enclosing pair of literal triple-backtick fence lines, with optional lowercase `json` marker and surrounding whitespace only. It accepts no surrounding prose, other language marker or nested fence. The body is unchanged and goes through the **same strict qualified parser/scorer**: no numeric-string conversion, arithmetic evaluation, prose extraction, duplicate-key repair, precision relaxation or rounding. This matches the wrapper actually present in the corpus; it is not a general Markdown processor.

## Official reproduction versus supplementary counts

All score/field numerators below use the **48 retained outputs**, including unparseable ones. E and F are zero in every row.

| Scope | Official JSON / D | Fence-only supplementary JSON / D | E / F in either scoring |
|---|---:|---:|---:|
| All retained (n=48) | 4/48; 2/48 | 46/48; 11/48 | 0/48; 0/48 |
| Diagnostic stage (n=32) | 3/32; 1/32 | 30/32; 8/32 | 0/32; 0/32 |
| Training-designated stage (n=16) | 1/16; 1/16 | 16/16; 3/16 | 0/16; 0/16 |

There are **44/48 fenced responses** (29 diagnostic, 15 training-designated); 42 of these become parseable. Responses **#7 (d10)** and **#32 (d16)** remain invalid JSON: respectively `0.5 / 0.059879` and `1.8×10^-9` occur where JSON requires a number. They are not repaired, and no method/decision/calculation attribution is made for them. This strict analysis independently confirms the issue's exploratory counts of 44 fenced, 46 parseable and 11 correct decisions; ordinary JSON parsing is not substituted for the qualified gate.

Official J=0/48, U=2/48; supplementary J=0/48, U=11/48. Qualified per-field successes are **test/effect/SE/statistic/p = 2/0/0/0/0 officially**, versus **24/2/0/0/0 supplementary**, each out of 48. Evidence is never filtered on decision correctness.

## Error attribution after fence removal

These categories overlap: wrong method selection can cause a wrong numerical answer; missing decisions, quoted numbers and precision violations can coexist. Semantic attribution below is restricted to the **46 parseable diagnostic objects**.

| Field | Correct | Missing | Invalid enum/type | Wrong valid enum |
|---|---:|---:|---:|---:|
| Statistical test | 24/46 | 0/46 | 0/46 | 22/46 |
| Decision | 11/46 | 25/46 | 0/46 | 10/46 |

The apparent method competence is uneven: for truly pooled tasks, **19/23** parseable objects select the correct method (4 wrong); for paired tasks, only **5/23** do (18 wrong). There are 24 observed responses per true method, with one residual parse failure each. Supplementary D is 7/24 pooled and 4/24 paired; officially it is 0/24 and 2/24. A correct decision does not establish correct method or evidence.

| Required number | Numeric tokens /46 | Strings /46 | Wrong precision /numeric tokens | Qualified correct /48 | Within 1e-8 of reference /numeric tokens |
|---|---:|---:|---:|---:|---:|
| Effect | 37 | 9 | 30/37 | 2/48 | 15/37 |
| SE | 36 | 10 | 8/36 | 0/48 | 0/36 |
| Statistic | 36 | 10 | 10/36 | 0/48 | 0/36 |
| p | 36 | 10 | 26/36 | 0/48 | 0/36 |

No numeric fields are missing or other invalid scalar/container types among the 46 objects. Strings are reported separately and never interpreted as numbers. Thirteen effect tokens are within 1e-8 of the reference but have wrong lexical precision—genuine precision-only failures for that field, not calculation errors.

Conversely, even among tokens **at the required precision**, **5/7 effects, 28/28 SEs, 26/26 statistics and 10/10 p-values fail qualified numerical agreement**. Across all numeric tokens, the smallest absolute SE/statistic/p discrepancies are respectively **0.0387713240, 0.0691349796 and 0.0132422559**, far beyond the contract's half-rounding-cell allowances plus 1e-8. These are substantive discrepancies for the required test, not fence/precision artifacts. Response #4 (d09), for example, reports SE **0.1414** versus frozen **0.473462423711393**, and statistic **4.5942** versus **1.3728650204270885**, both at four-place precision. Response #42 reports negative SE −0.0477; #43 reports negative p −1.7352e−11. The latter remain JSON numbers but are mathematically inadmissible values.

The 1e-8 comparison is **descriptive only**, using the existing reference-qualification tolerance. It grants no new field credit. A correctly rounded field can exceed 1e-8 and still satisfy the original precision-aware scorer; the tests explicitly cover that distinction. No additional sensitivity or alternate success rule is applied.

## Reward variation, evidence floor and decision

Official outcome reward remains R_B=D: **2/48 positive rewards (4.17%)**, **10/12 all-zero groups**, **2/12 mixed groups (16.67%)**, and no all-one groups. The only mixed groups are d10 and d04, each with one correct decision among four. In the actual training-designated batch, **1/4 groups is mixed and 3/4 are all zero**; only **1/16 outputs is rewarded**. The saturation stop required two successive batches and did not fire; that does not establish an adequate training signal.

Fence-only supplementary scoring would yield 11/48 positive decisions and 8/12 mixed groups (training-designated: 3/16 and 2/4), but those were **not the rewards used**. Even that diagnostic leaves **E=F=0**. Official F cannot reach 58/64 even if all 16 missing outputs were compliant: its maximum would be 16/64. No feasibility gate is retrospectively promoted to PASS.

Under the [approved research design](outcome_rl_evidence_design.md), the experiment needs baseline competence, compliance and evidence above the floor to study whether RL improves answers while degrading evidence. This configuration does not demonstrate those prerequisites. Repairing autograd would not resolve the observed method/calculation failures or the evidence floor. The data do not prove the checkpoint can never learn statistics; they do justify stopping **this frozen checkpoint/prompt/no-tool configuration** without further training investment. Neither RL-induced improvement nor degradation can be estimated here.

If the investigator wishes to pursue the broader hypothesis, consider a **separately approved, inference-only baseline screen**, before any training work: predeclare one alternative checkpoint/revision and its bounded resource plan; run the same 16 permanently development-only prompts, four rollouts each (64 outputs), with the existing reporting contract and applicable frozen sampling/token limits. Use native templates with CPU reference/token-length checks first. Require the original baseline gates prospectively (F≥58, truncation≤3, D=13–57, E=7–57, ≥4 mixed groups out of 16); stop on failure without prompt tuning, resampling or a model sweep. Passing would justify considering a new technical training proposal, not the A/B pilot or a scientific claim. These reused development cases must never become held-out evaluation. No particular alternative model is endorsed without evidence, and no screen is authorized or run by this retrospective.

## Reproduction and review boundary

[analyze.py](../experiments/outcome_probe/retrospective/analyze.py) and [counts.json](../experiments/outcome_probe/retrospective/counts.json) retain input/source hashes, both score sets, every response index/category, group reward vectors/advantages, stage/method counts and explicit denominators. The script rechecks every official score and original group advantage before reporting. Using the existing CPU environment (Python 3.13.12, NumPy 2.2.6, SciPy 1.16.3), write to a new output path:

```sh
python -m experiments.outcome_probe.retrospective.analyze --output /tmp/new-retrospective-counts.json
python -m pytest tests/test_outcome_retrospective.py tests/test_outcome_probe.py tests/test_statistical_verifier.py -q
```

**160 focused CPU tests pass**: 19 retrospective checks plus 141 prior tests. Coverage includes strict fence boundaries, residual malformed/duplicate/nonfinite JSON, no string coercion, precision versus numerical agreement, categorical distinctions and exact corpus reproduction. All historical/scientific files remain unchanged. No model calls/downloads, new model responses or statistical tasks, GPU resources, dependency installation, training repair or execution occurred. No applicable repository/parent AGENTS.md was found; the current host file was read and empty. No allowance-exhaustion signal or paid-credit purchase/top-up was observed; remaining allowance is not exposed to tools. Stop for investigator review.
