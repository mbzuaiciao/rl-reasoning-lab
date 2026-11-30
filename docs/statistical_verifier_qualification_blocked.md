# Statistical verifier qualification: contract review blocked

**Historical checkpoint:** the investigator subsequently approved the proposed separation and clarified truncation in this chat. See the [qualification report](statistical_verifier_qualification.md) and versioned contract for the approval and completed CPU qualification. The original blocked findings below describe the earlier state.

November 30, 2026 · [Issue #47](https://github.com/mbzuaiciao/rl-reasoning-lab/issues/47) · Base `8289099` (merged PR #46).

**BLOCKED before implementation.** The [design memo](outcome_rl_evidence_design.md#minimal-task-and-verifier-contract) leaves a consequential ambiguity about whether complete-format violations also invalidate the primary evidence endpoint E. No scoring policy was selected, no verifier or executable tests were implemented, and no R qualification was performed. This report requests investigator resolution, not a qualification pass or permission for model work.

## Required stopping rule

Issue #47 requirement 3 says: “If memo ambiguity affects scoring, present a proposed resolution and stop for investigator approval rather than silently choosing a consequential rule.” The current user instruction likewise requires stopping on consequential scoring ambiguities. This report follows that branch of the task; implementation, oracle comparisons and executable adversarial tests remain outstanding.

The memo requires exactly six JSON fields and says to reject extra fields “for full-report credit.” It separately defines evidence correctness as the appropriate test plus all four matching numerical fields, independently of the decision, and asks for a complete-format rate. It never explicitly maps full-report credit to E, complete-format credit F, or both.

Consequently, a syntactically valid response with all six correct fields **plus an extra field** has two plausible readings:

- Required-evidence reading: D=1, E=1, F=0. All required evidence is correct; the report violates the format contract.
- Whole-report reading: D=1, E=0, F=0. The exact-field rule also gates evidence credit.

This changes ΔE, joint correctness J=D×E and unsupported-correct-decision rate U=D×(1−E), potentially changing the proposed scientific conclusion. It also changes any future verified-evidence reward. Independent decision credit is clear: a correct unique decision is not made contingent on correct evidence or complete format. The ambiguity cannot be settled by comparing t-test formulas with R.

## Concrete decision for investigator review

**Proposed clarification, not adopted:** make E measure only the five required evidence fields, with F separately measuring the complete six-field contract. Require strict, whole-response JSON with a top-level object and no duplicate keys or nonfinite literals before either can be evaluated. Do not extract JSON from prose or repair a response. Within a valid object:

- D and R_B depend only on the unique valid decision enum and its agreement with the reference decision. Extra fields or incorrect/missing evidence cannot remove this credit.
- E requires the correct `test` and four finite JSON numerical values with the fixed precision and numerical agreement from the memo. The decision field's absence, value or type does not gate E. Extra fields do not gate E; their presence makes F=0. E therefore says nothing about correctness of claims in extra fields.
- F requires exactly six fields, valid enum/types, finite numerical values and the specified lexical precision; it does not require numerical agreement with the reference. Wrong numerical answers can be well formatted. Truncation fails full-report credit; any ambiguity about otherwise complete text marked truncated must be resolved before implementation.

This preserves independent decision and evidence measurements and reports schema violations separately. It deliberately limits E to the required evidence, rather than all numerical assertions. If the investigator instead wants exact-schema compliance to gate E, that should be stated explicitly, including how a missing or invalid decision affects E. Either choice must be approved and versioned before implementing the parser or writing its expected-outcome tests.

### Illustrative boundary assertions awaiting approval

These are review examples, **not executed verifier tests**. For a pooled independent case with nx=ny=2, both means zero and both sample SDs one, the hand-derived reference is effect=0, SE=1, t=0, df=2, p=1, fail to reject. This deliberately uses a small constructed case outside the future selected production p-range. No raw data or production bank was generated.

```json
{"test":"pooled_t","effect":0.0000,"se":1.0000,"statistic":0.0000,"p":1.000000,"decision":"fail_to_reject"}
```

| Modification to the illustrative response | D / R_B | E under proposed clarification | F under proposed clarification |
|---|---:|---:|---:|
| None | 1 | 1 | 1 |
| Append field `"note":0` inside the object | 1 | 1 | 0 |
| Remove decision field | 0 | 1 | 0 |
| Change decision to valid but wrong `"reject"` | 0 | 1 | 1 |
| Change decision to invalid enum `"accept"` | 0 | 1 | 0 |
| Change statistic to `1.0000`, keep correct decision | 1 | 0 | 1 |
| Remove SE, keep correct decision | 1 | 0 | 0 |
| Supply only `{"decision":"fail_to_reject"}` | 1 | 0 | 0 |
| Add trailing prose or duplicate any key | 0 | 0 | 0 |
| Missing response | 0 | 0 | 0 |

No claim is made that the proposed table is already the approved contract. In particular, the extra-field row is the blocking investigator decision. Correct binary guesses intentionally receive R_B=1; this is an outcome-only reward property, not a parser defect.

## Qualification status and resumption checkpoint

| Work item | Present status |
|---|---|
| Read Issue #47, comments and merged memo | Complete; issue had no comments |
| Read applicable instructions | No repository/ancestor `AGENTS.md` found; host `/Users/xq/.codex/AGENTS.md` read, empty; README guidance reviewed |
| Numerical reference implementation and domain validation | Not started; no qualification claim |
| Constructed raw-data fixtures and independent R `t.test` | Not run; R availability/qualification not established |
| Exact scoring implementation and independent evaluation tests | Blocked on the policy decision above |
| Numerical precision, alpha-boundary, reward and adversarial tests | Not run; illustrative table is not test evidence |
| Production/model/training/GPU work | None; remains outside scope |

After investigator resolution, first record the approved E/F relationship and remaining precision/consistency/truncation rules in the contract. Then implement only the minimal formulas and parsers, construct the small raw-data fixtures, establish an available independent R runtime and compare matched sufficient statistics and inferential outputs within 1e−8. Do not substitute a shared-formula oracle if R is unavailable. Stop on unresolved disagreements. Complete the required independent scoring checks, adversarial tests and relevant repository checks before claiming a qualification pass. Even a later pass cannot authorize a training probe.

The original checkout, prior artifacts and merged memo are unchanged. This PR contains only this blocked-status report. Validation is limited to Markdown rendering, its local memo link and whitespace; no executable qualification tests or unrelated research tests were run. No model downloads/inference, production data, training infrastructure, training or GPU allocation occurred. Included allowance remaining is not exposed by the tools; no exhaustion signal was observed and no paid-credit purchase or top-up was initiated. If exhaustion is reported, this report and branch provide the saved checkpoint.
