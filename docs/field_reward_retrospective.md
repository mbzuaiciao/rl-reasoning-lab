# Retrospective field-level reward feasibility

December 1, 2026 · [Issue #84](https://github.com/mbzuaiciao/rl-reasoning-lab/issues/84).

**Stop and reassess.** Both V and H vary in only **one of three D-saturated groups**, below the fixed requirement of two. The d02 ranking includes a substantive evidence distinction, alongside formatting effects, but this small retrospective does not justify fresh prospective reward qualification under the investigator's heuristic. PR #83 remains a valid **NO-GO for the frozen Qwen3 configuration**; no gates or scoring contracts change.

## Scope and fixed analysis

Only the **16 observed responses in four complete groups** from [PR #83](https://github.com/mbzuaiciao/rl-reasoning-lab/pull/83) are analyzed. The remaining **48 slots are unobserved**. No earlier attempts or Fisher-R1 responses enter the analysis. Reviewed the [original outcome-RL design](outcome_rl_evidence_design.md), [qualified verifier v1.0.0](statistical_verifier_qualification.md) and [#78 results/provenance](qwen3_fresh_screen_results.md). The persistent RLVR worktree was clean; fetched latest main `f2bd972` and created `codex/rlvr-issue84-field-rewards`, preserving the previous branch. Repository (including hidden paths) and filesystem-ancestor AGENTS.md searches found none; `/Users/xq/.codex/AGENTS.md` was read and empty.

[plan.json](../experiments/field_reward_retrospective/plan.json) recorded the issue's definitions **before computing new group results**: D is existing binary decision credit; V is the mean of five existing binary field credits (test, effect, SE, statistic, p); H=(D+V)/2, illustrative equal weights. E remains the original all-or-nothing evidence score, and F the original format score. Invalid/missing fields retain existing behavior; no extraction, repair, rescoring contract or weight tuning. These are terminal reported-field rewards, not step-level process supervision.

The fixed descriptive rule requires V and H variation in at least two of the three D-saturated groups, with at least one substantively better evidence distinction in each. Failure or indeterminate substantive evidence means stop and reassess. This is an investigator-proposed exploratory heuristic, not a significance test, generalization claim, trainability criterion or demonstration of improved reasoning.

## Reproduced results

The read-only [CPU script](../experiments/field_reward_retrospective/analyze.py) verifies all entries of the original evidence manifest and all locally retained executed-source hashes, checks frozen references against the existing formulas at the qualification's 1e-8 tolerance, asserts exact retained score equality, and checks the four complete groups/slots. The worker-only checkpoint-manifest file is unavailable locally and explicitly excluded from the executed-source comparison; it is not an analysis input. Original **D/E/F=15/0/9 out of 16**, field counts **16/15/3/2/0**, four native-EOS groups and zero truncations reproduce. All historical manifests and results remain unchanged.

Advantages below use `(reward−group mean)/population SD`, with **zero for constant groups**, no epsilon. Values are displayed to six decimals; calculations use full precision. E is constant zero in every group (range/variance/advantages zero); F is reported per response, not proposed as a reward.

<!-- BEGIN REPRODUCIBLE TABLES -->
| Response | D | test/effect/SE/t/p | E | F | V | H | p/decision |
|---|---:|---|---:|---:|---:|---:|---|
| d01.1 | 1 | 1/1/0/0/0 | 0 | 0 | 0.4 | 0.7 | true |
| d01.2 | 1 | 1/1/0/0/0 | 0 | 0 | 0.4 | 0.7 | true |
| d01.3 | 1 | 1/1/0/0/0 | 0 | 0 | 0.4 | 0.7 | true |
| d01.4 | 1 | 1/1/0/0/0 | 0 | 0 | 0.4 | 0.7 | true |
| d02.1 | 1 | 1/1/1/0/0 | 0 | 1 | 0.6 | 0.8 | true |
| d02.2 | 1 | 1/1/1/1/0 | 0 | 1 | 0.8 | 0.9 | true |
| d02.3 | 1 | 1/1/1/1/0 | 0 | 1 | 0.8 | 0.9 | true |
| d02.4 | 1 | 1/0/0/0/0 | 0 | 0 | 0.2 | 0.6 | null |
| d03.1 | 1 | 1/1/0/0/0 | 0 | 1 | 0.4 | 0.7 | true |
| d03.2 | 1 | 1/1/0/0/0 | 0 | 0 | 0.4 | 0.7 | true |
| d03.3 | 1 | 1/1/0/0/0 | 0 | 1 | 0.4 | 0.7 | true |
| d03.4 | 1 | 1/1/0/0/0 | 0 | 1 | 0.4 | 0.7 | true |
| d04.1 | 1 | 1/1/0/0/0 | 0 | 1 | 0.4 | 0.7 | true |
| d04.2 | 1 | 1/1/0/0/0 | 0 | 1 | 0.4 | 0.7 | true |
| d04.3 | 0 | 1/1/0/0/0 | 0 | 1 | 0.4 | 0.2 | true |
| d04.4 | 1 | 1/1/0/0/0 | 0 | 0 | 0.4 | 0.7 | true |

| Group | Reward | Vector (slots 1–4) | Range | Population variance | Standardized advantages |
|---|---|---|---:|---:|---|
| d01 | D | 1, 1, 1, 1 | 0.000 | 0.000000 | 0, 0, 0, 0 |
| d01 | V | 0.4, 0.4, 0.4, 0.4 | 0.000 | 0.000000 | 0, 0, 0, 0 |
| d01 | H | 0.7, 0.7, 0.7, 0.7 | 0.000 | 0.000000 | 0, 0, 0, 0 |
| d02 | D | 1, 1, 1, 1 | 0.000 | 0.000000 | 0, 0, 0, 0 |
| d02 | V | 0.6, 0.8, 0.8, 0.2 | 0.600 | 0.060000 | 0, 0.816497, 0.816497, -1.632993 |
| d02 | H | 0.8, 0.9, 0.9, 0.6 | 0.300 | 0.015000 | 0, 0.816497, 0.816497, -1.632993 |
| d03 | D | 1, 1, 1, 1 | 0.000 | 0.000000 | 0, 0, 0, 0 |
| d03 | V | 0.4, 0.4, 0.4, 0.4 | 0.000 | 0.000000 | 0, 0, 0, 0 |
| d03 | H | 0.7, 0.7, 0.7, 0.7 | 0.000 | 0.000000 | 0, 0, 0, 0 |
| d04 | D | 1, 1, 0, 1 | 1.000 | 0.187500 | 0.57735, 0.57735, -1.732051, 0.57735 |
| d04 | V | 0.4, 0.4, 0.4, 0.4 | 0.000 | 0.000000 | 0, 0, 0, 0 |
| d04 | H | 0.7, 0.7, 0.2, 0.7 | 0.500 | 0.046875 | 0.57735, 0.57735, -1.732051, 0.57735 |

Nonconstant groups (out of four): {'D': 1, 'V': 1, 'H': 2}. D-saturated groups with both V/H variation: ['d02'] (1/3).

| Response | SE | t | p | Field diagnosis (effect; SE; t; p) |
|---|---:|---:|---:|---|
| d01.1 | 0.4714 | 2.3333 | 0.0284 | ok; value; value; precision+value |
| d01.2 | 0.4714 | 2.3333 | 0.0294 | ok; value; value; precision+value |
| d01.3 | 0.4714 | 2.3333 | 0.0305 | ok; value; value; precision+value |
| d01.4 | 0.4714 | 2.3333 | 0.0276 | ok; value; value; precision+value |
| d02.1 | 0.2887 | -1.3840 | 0.184087 | ok; ok; value; value |
| d02.2 | 0.2887 | -1.3856 | 0.181516 | ok; ok; ok; value |
| d02.3 | 0.2887 | -1.3856 | 0.185500 | ok; ok; ok; value |
| d02.4 | "0.2452" | "-1.6325" | "0.120000" | invalid; invalid; invalid; invalid |
| d03.1 | 0.5568 | -1.7071 | 0.098000 | ok; value; value; value |
| d03.2 | 0.4950 | -1.9200 | 0.0652 | ok; value; value; precision+value |
| d03.3 | 0.6792 | -1.4000 | 0.173985 | ok; value; value; value |
| d03.4 | 0.5669 | -1.6775 | 0.109000 | ok; value; value; value |
| d04.1 | 0.1673 | 2.3938 | 0.032850 | ok; value; value; value |
| d04.2 | 0.1871 | 2.1381 | 0.048280 | ok; value; value; value |
| d04.3 | 0.1871 | 2.1361 | 0.050000 | ok; value; value; value |
| d04.4 | 0.1308 | 3.0583 | 0.0085 | ok; value; value; precision+value |

| Frozen reference | SE | t | p | df |
|---|---:|---:|---:|---:|
| d01 | 0.408248290464 | 2.694438717061 | 0.013242786406 | 22 |
| d02 | 0.288675134595 | -1.385640646055 | 0.193307053251 | 11 |
| d03 | 0.697614984549 | -1.361782675317 | 0.187049721119 | 22 |
| d04 | 0.144337567297 | 2.771281292110 | 0.018185272468 | 11 |

Input SHA-256 (all historical manifest entries verified):

- `experiments/qwen3_baseline_readiness/execution/issue78_run/receipts/remote/probe-output/results.json`: `b3689c2d6db47743bb82f641521619f2d73fa9db28829597243b2ab1a6f5a46f`

- `experiments/outcome_probe/development.json`: `c14447759c7faeaf7429ad7e044fe0aed9e8b36d270f58dd549682f696489aec`

- `experiments/statistical_verifier/verifier.py`: `3e17154a7789562ae1855432cd3e7c137f3139b1300476d1677e24e250cd9781`

- `experiments/statistical_verifier/contract.json`: `0b98e96079d9996224977fe8d66d2ecae38de481cb252dfbda915d3d648c5a89`

- `experiments/field_reward_retrospective/plan.json`: `6ba0111ff4e9518d7c47fb425c1617a16abd2d2dfebb473c40e82e5b00481012`
<!-- END REPRODUCIBLE TABLES -->

## Numerical and format diagnosis

Every response has all six fields, a valid test/decision enum and valid whole-response JSON; no fields are missing. In the diagnostic table, `invalid` means a nonnumeric token (all four numbers in d02.4 are strings), `precision` means incorrect lexical decimal places, and `value` means outside the **existing** rounding-cell half-unit plus 1e-8 tolerance, considered descriptively independently of lexical precision. This diagnostic supplies no alternative credit. A value failure alone does not identify its computational cause.

- **d01.1–4:** correct test/effect, substantially wrong SE (0.4714 versus 0.408248…) and t (2.3333 versus 2.694439…). Every p also has four rather than six decimals and disagrees numerically with the reference; adding zeros would not fix it. These are not precision-only failures. The shared SE/t error coexists with four different p values and yields no V/H distinction.
- **d02.1–3:** correct test/effect/SE. Slots 2/3 have verified t; slot 1's −1.3840 misses −1.385641… by about .00164, exceeding the .00005001 tolerance. Even an SE anywhere in the displayed 0.2887 rounding cell implies |t| about 1.38528–1.38576 from effect .4, excluding 1.3840. This establishes more than final-output rounding, but the small error's origin (intermediate approximation or arithmetic) is ambiguous; do not infer a particular method failure. All three p values are numerically wrong at correct lexical precision; slots 2/3 report identical verified t yet different wrong p values. Their p ordering is not captured by V.
- **d02.4:** all four numeric fields are strings, officially invalid. The literal effect text is numerically the correct effect, so its lost credit is solely a type issue. The displayed SE .2452 versus .288675…, t −1.6325 versus −1.385641…, and p .120000 versus .193307… also indicate substantive discrepancies, even though invalid types preclude official numeric verification. This is human inspection of retained text, not parsing strings into repaired responses. Thus d02's preference for slots 1–3 over 4 is not attributable solely to formatting: slots 1–3 contain verified SE, and slots 2/3 also verified t, where slot 4 displays clearly wrong quantities. The exact cause of slot 4's calculation is unknown.
- **d03.1–4:** all report the correct test/effect, but every SE/t/p value disagrees with the reference, by more than final rounding. Slot 2 additionally uses four p decimals. Slot 3 is numerically closer to the reference than its peers on these three quantities, yet receives the same V/H. No precision-only response or reward distinction occurs.
- **d04.1–4:** all SE/t/p triples are numerically wrong beyond final rounding; slot 4 additionally uses four p decimals. Slot 3 alone has a wrong decision. Its p=.050000 and `fail_to_reject` agree with each other under the strict rule but disagree with the frozen p=.018185…/`reject`. This is not the qualified verifier's near-.05 reference rounding ambiguity: the reference is far from .05. V ties every response, and H inherits precisely D's ranking.

Thus **six** responses (d01.1–4, d03.2 and d04.4) have wrong p precision, one has numeric strings, and nine satisfy F; all 16 also have numerical discrepancies on valid numeric fields or, for d02.4, visibly discrepant numeric strings. There are **no wholly format/precision-only response failures**. The diagnostic distinguishes clear large errors from the smaller ambiguous d02.1 t error; it cannot reconstruct hidden calculations or reliably attribute pooled-versus-paired formula misuse merely from the correct test labels.

## Signal interpretation and limits

In d02, V/H rank **2=3 >1 >4**. Slots 2/3 verify four fields; slot 1 verifies three; slot 4 only the test. This partially favors substantively better reported evidence, but rewards type compliance too and leaves all p errors unresolved. Since D is constant, H is an affine transformation of V: their standardized advantages are identical. Slot 1's advantage is zero because its reward equals the group mean despite its intermediate rank. In d01/d03 all advantages remain zero. In d04, H is an affine transformation of D and adds no standardized signal. Across all four groups the nonconstant counts are D=1, V=1, H=2; only d02 adds distinctions beyond D saturation. The fixed heuristic fails regardless of how conservatively d02.1's small error is adjudicated.

Fields are dependent: t derives from effect/SE and p from t/df; five credits are not five independent pieces of evidence. Correct test/effect are easy here (16/16 and 15/16 credits); the sixteenth effect is a correct-looking string. These easy fields provide V=.4 even when all harder numeric evidence fails. Correlated errors can lose several credits together, while tiny threshold crossings or type changes can create discrete jumps. No field-credit ranking expresses how close an incorrect number is.

Reported-p/decision consistency is true for **15/15 eligible responses**, null for d02.4; this does not establish p correctness (0/16 p credits). Nor does it establish calculation consistency: d02.2/3 share t but differ in p. As another descriptive check using the existing Student-t distribution (`2*scipy.stats.t.sf(abs(t), df)`), d04.2's t=2.1381 at df=11 implies p≈.055789, contrary to its reported .048280 and reject decision; d04.3's t=2.1361 implies ≈.055983, not .050000. These are observations about reported arithmetic, not alternate scores or hidden reasoning.

H deliberately gives partial evidence credit to wrong decisions: observed d04.3 has D=0, V=.4, H=.2. In general, D=0,V=1 and D=1,V=0 both receive H=.5. Optimizing this could encourage collecting easy fields, reporting inconsistent calculations/decisions, or gaming lexical thresholds; the existing evidence axis does not enforce internal calculation consistency. Verified reported evidence never demonstrates faithful hidden reasoning. No weights or variants were adjusted in response to these results.

Four selected development tasks, four completions each, and a format-triggered early stop provide a small, dependent, selected retrospective. D saturation is local to these samples; it does not establish population reward saturation or inability to learn. One observed additional distinction is not evidence of useful gradients, causal RL benefit, held-out generalization or sufficient training signal. Conversely, failure of this heuristic does not disprove field rewards elsewhere. Preserve the original design and NO-GO; any future proposal needs separate investigator review and prospective authorization. **No follow-on experiment is authorized here.**

## Reproduction and review stop

Use an existing CPU environment containing SciPy, pytest and Ruff; no installation is required for the recorded checks. From the repository root:

```sh
python -m experiments.field_reward_retrospective.analyze > /tmp/issue84-tables.md
python -m pytest tests/test_statistical_verifier.py tests/test_qwen3_baseline.py tests/test_qwen3_sampling.py -q
ruff check experiments/field_reward_retrospective
ruff format --check experiments/field_reward_retrospective
git diff --check
```

**Validation: 105 focused CPU tests pass; Ruff lint/format, historical hash checks, exact table reproduction and whitespace checks pass.** The script's stdout reproduces exactly the block between the table markers above (including source hashes). It reads retained text only and never invokes model/provider code. Runtime reused Python 3.13.12 / SciPy 1.16.3; no new dependencies, data, inference, training, model downloads, GPU allocation, cloud resources or infrastructure. No Fisher-R1 or shared frontend/status files were edited. Included allowance remained available during work; no paid fallback/reset/top-up was invoked. Open the narrowly scoped PR against main and **stop for investigator review**, without merge or automatic continuation.
