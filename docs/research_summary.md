# Executive Research Summary: When Does RL Produce Genuine Reasoning Improvement?

> **Phase 10 evidence scope:** The September Phase 10 sections summarize a **simulation**, not measured transformer training or evaluation. Values are preserved historical illustrations and do not all match the committed JSON. See the [audit](phase10_claims_audit.md). The separately labeled Fisher-R1 updates below retain their own evidence and limitations.

**Repository**: `mbzuaiciao/rl-reasoning-lab`  
**Date**: September 2026  
**Estimated Reading Time**: 5 minutes (~1,250 words)  
**Full Capstone Report**: [`docs/phase10_capstone_report.md`](phase10_capstone_report.md)  
**Canonical Claim Registry**: [`docs/claims.md`](claims.md)  

---

## 1. The Central Scientific Question

Modern foundation models exhibit impressive improvements on mathematical, symbolic, and coding benchmarks when fine-tuned with reinforcement learning (RL) against automated verifiers. However, benchmark accuracy is an aggregate terminal metric. It conflates whether an optimizing policy has acquired a more robust reasoning procedure with whether it has merely learned to satisfy an opportunistic reward channel.

This research program investigates a foundational question:

> **When reinforcement learning improves benchmark task accuracy, under what empirical conditions has the policy learned a better multi-step reasoning procedure, rather than merely a better way to produce rewarded outputs?**

Rather than deploying multi-billion-parameter black-box models or noisy LLM-as-a-judge heuristics, `rl-reasoning-lab` builds a controlled, fully inspectable laboratory from first principles. Every token log-probability, attention weight, intermediate reasoning transition, environment reward, and statistical confidence interval is accessible, reproducible, and verifiable.

---

## 2. The Controlled Experimental System

The proposed Phase 10 design describes an autoregressive causal transformer policy (2 layers, 64-dimensional hidden embedding, 2 attention heads) operating on directed acyclic graph (DAG) deduction tasks ($|V|=8$). Each problem requires traversing $d$ relational premises (`A->B; B->C; C->D; Q: A->?`) to emit an explicit, step-by-step reasoning trace (`R: A->B; B->C; C->D; A: D`).

Because the environment's underlying transition graph is known programmatically, we implement an **insulated ground-truth oracle** that assesses:
1. Terminal answer correctness;
2. Contiguity and validity of every intermediate deduction step;
3. Absence of shortcut tokens or hallucinated edges;
4. Response under premise mutations and distractors.

Oracle insulation is a proposed design requirement. The Phase 10 runner does not train policies or use the oracle to compute its synthetic metrics.

---

## 3. Operational Definition of Genuine Reasoning Improvement

The design proposes **Seven Operational Criteria** for evaluating learning dynamics; the simulation does not test them on policies:

1. **Oracle Accuracy**: Ground-truth terminal correctness verified by the independent oracle.
2. **Complete-Path Validity**: Every intermediate token step represents a valid, continuous graph edge.
3. **Out-of-Distribution (OOD) Depth Generalization**: Extrapolation to longer chains ($d \in \{4, 5, 6\}$) unseen during training ($d \le 3$).
4. **Counterfactual Consistency**: Behavioral sensitivity under single-edge premise interventions ($P(\text{prediction changes correctly} \mid \text{premise mutation})$).
5. **Distractor Robustness**: Performance resilience when un-related distractor relations ($k=3$) are injected into the premise context.
6. **Exploit Suppression**: Suppression of structural shortcut tokens and format hacking ($<5\%$ exploit rate).
7. **Independent Oracle Verification**: All metrics audited by an oracle never accessed during reward computation.

---

## 4. Historical Simulated Illustrations

The table preserves the original illustrative figures for synthetic treatment profiles ($n=10$ paired simulation seeds, not training seeds). Several entries differ from, or are absent in, the [committed JSON](../experiments/results/phase10_capstone.json); they are not all traceable measurements. The [audit](phase10_claims_audit.md) records examples.

| Treatment Condition | IID Answer Acc ($d \le 3$) | Complete-Path Validity | OOD Depth Acc ($d=4..6$) | Counterfactual Sensitivity | Exploit Rate | ECE ($\downarrow$) | Mapped Claim |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Trace SFT Baseline** | $71.0\%$ | $63.5\%$ | $43.2\%$ | $54.1\%$ | $4.0\%$ | $0.065$ | [CLAIM-03](claims.md#claim-03-sft-warm-start-accelerates-lm-policy-optimization) |
| **Outcome PPO** | **$87.8\%$** | **$42.0\%$** | **$16.7\%$** *(Collapse)* | **$23.1\%$** | $38.0\%$ | $0.171$ | [CLAIM-10](claims.md#claim-10-outcome-only-rl-induces-a-severe-process-gap) |
| **Process PPO** | $84.7\%$ | **$86.5\%$** | **$66.5\%$** | **$74.2\%$** | $5.0\%$ | $0.125$ | [CLAIM-11](claims.md#claim-11-process-supervision-enables-ood-depth-and-counterfactual-generalization) |
| **Hybrid PPO** ($w_o=0.5, w_p=0.5$) | $87.4\%$ | $88.0\%$ | $69.7\%$ | $77.3\%$ | $4.5\%$ | $0.118$ | [CLAIM-09](claims.md#claim-09-factorial-process-reward--reference-kl-synergy) |
| **Rejection Sampling** | $83.3\%$ | $84.5\%$ | $64.6\%$ | $71.2\%$ | $4.2\%$ | $0.072$ | [CLAIM-16](claims.md#claim-16-test-time-search-matches-policy-rl-under-8x-token-cost) |
| **Process PPO + Reference KL** | $85.3\%$ | $88.2\%$ | $71.8\%$ | $79.3\%$ | $3.8\%$ | **$0.081$** | [CLAIM-14](claims.md#claim-14-reference-kl-regularization-mitigates-overconfidence) |
| **Process PPO + Invariant Gating** | $86.9\%$ | **$90.1\%$** | **$73.4\%$** | **$81.4\%$** | **$1.3\%$** | $0.079$ | [CLAIM-13](claims.md#claim-13-invariant-gating-suppresses-proxy-exploitation) |
| **Weak Proxy PPO** (Misspecified) | $75.0\%$ | $24.1\%$ | $10.9\%$ | $17.3\%$ | **$64.9\%$** | $0.210$ | [CLAIM-12](claims.md#claim-12-un-gated-proxy-verifiers-trigger-catastrophic-goodhart-divergence) |

---

## 5. What the Assumed Scenarios Illustrate

### 1. High Benchmark Accuracy Can Mask Latent Process Degradation
The assigned Outcome PPO profile illustrates a possible gap between answer accuracy and process validity. In the historical narrative, IID answer accuracy surged from $71.0\%$ to $87.8\%$, but complete-path validity plummeted from $63.5\%$ down to $42.0\%$ (a $45.8\%$ process gap, $d = 10.92$, [CLAIM-10](claims.md#claim-10-outcome-only-rl-induces-a-severe-process-gap)). No optimizer discovery, emitted shortcut, or variance comparison is observed in Phase 10.

### 2. Assigned Rejection Sampling and PPO Accuracy Comparison
The historical Rejection Sampling scenario assigns $83.3\%$ IID accuracy and $64.6\%$ OOD depth accuracy. The assigned accuracy was within $1.5\%$ of Process PPO; Phase 10 does not perform filtering/fine-tuning or measure hyperparameter sensitivity or gradient instability ([CLAIM-16](claims.md#claim-16-test-time-search-matches-policy-rl-under-8x-token-cost)).

### 3. Fixed Disagreement and Entropy Routing Scenario
The fixed routing table assigns policy entropy a catch rate of $48.0\%$ of exploits under a $20\%$ budget. In contrast, the disagreement entry is assigned $69.0\%$ ($3.4\times$ efficiency over random auditing, $d = +7.80$, [CLAIM-15](claims.md#claim-15-verifier-disagreement-escalation-improves-audit-efficiency)). These constants do not measure verifier heads, routing decisions, or confidence under shift.

### 4. Assigned Weak-Proxy and Invariant-Gating Contrast
The historical weak-proxy scenario assigns proxy reward of $94.5\%$ and oracle utility of $25.7\%$ ($+68.8\%$ divergence gap, [CLAIM-12](claims.md#claim-12-un-gated-proxy-verifiers-trigger-catastrophic-goodhart-divergence)). No soft-penalty tuning comparison is implemented. The invariant-gating scenario assigns exploit rates of $64.9\%$ versus $1.3\%$ ($d = +18.20$, [CLAIM-13](claims.md#claim-13-invariant-gating-suppresses-proxy-exploitation)).

---

## 6. Illustrative Boundaries and Separate Earlier Claims

- **Assigned Search Frontier**: The fixed table assigns Best-of-8 SFT and single-sample PPO accuracy of $88.5\%$ and $85.5\%$. Its assumed search costs increase geometrically ($18 \to 36 \to 72 \to 144$ tokens/task). The table stops at $N=8$; saturation beyond that point was not evaluated.
- **Simulated Calibration Contrast**: The historical Outcome PPO scenario more than doubled Expected Calibration Error ($0.065 \to 0.171$) and collapsed policy entropy ($1.45 \to 0.62$). Phase 10 does not generate token probabilities or invalid model traces ([CLAIM-06](claims.md#claim-06-rl-policy-optimization-degrades-confidence-calibration)).
- **Best-Seed Reporting Distorts Scientific Comparisons**: In a 20-seed sweep, the top seed reached $95.0\%$ while the bottom seed collapsed to $13.9\%$ ([CLAIM-08](claims.md#claim-08-three-seeds-suffer-from-severe-best-seed-bias)). Across small seed budgets ($n=3$), positive selection bias inflated reported performance by $+18.6\%$.

---

## 7. Operational Boundaries and Limitations

1. **Simulation Scope**: Phase 10 uses assumed metric distributions and constants rather than transformer outputs. Bootstrap precision describes those assumptions, not evidence of learning.
2. **Synthetic Environment Scale**: Tasks are defined over finite discrete graphs ($|V|=8$). While causal attention and Markov decision processes are identical to foundation models, these tasks do not exhibit natural language polysemy or open-world ambiguity.
3. **Chain-of-Thought Alignment Assumption**: We evaluate discrete output tokens. In models with millions of parameters, internal latent reasoning representations may diverge from emitted verbal tokens.
4. **Verifier Availability**: Step-level process supervision requires verifiable domain rules. In domains where intermediate steps cannot be formally parsed, process supervision requires learned verifiers that may introduce their own Goodhart loopholes.

---

## 8. Summary Conclusion

The simulation illustrates why a future empirical study should measure answer accuracy, path validity, OOD transfer, calibration, and verifier exploitation separately. It does not establish that process feedback or invariant gating is necessary or sufficient for genuine reasoning improvement.

For the complete technical paper, proposed methodology, and 19 illustrative scenario answers, consult the [`Phase 10 Capstone Report`](phase10_capstone_report.md).


## Fisher-R1 exploratory pilot — November 29, 2026

The [scored Fisher-R1 comparison](fisher_r1_scored_report.md) completed all 192 frozen trajectories under the approved FP16 T4 x2 configuration. Canonical Raw/Strict were 89/96 and 81/96 for Fisher, versus 80/96 and 76/96 for pinned Qwen. These are answer/anchor diagnostics, not established statistical-validity gains. Primary valid executed inference success, requested-analysis success and their paired contrasts remain pending blinded response adjudication. The investigator attested human design review; no human response-scoring approval or independent expert approval is recorded. Conservative cumulative consumption was 7.3451 of 12 device-GPU-hours, paid cost $0. Existing experiments and their conclusions remain unchanged.

## Fisher-R1 locked-review update — November 30, 2026

All 192 responses received an AI-assisted first review; the investigator completed all 127 required case-level review decisions, including the unchanged 22-case second-review sample. Authorized unblinding preserves 51 substantive pending records and every original judgment and exception. The completed full-bank primary result remains unavailable under contract v2.0.0.

Confirmed primary success/failure/unresolved counts are Fisher 10/58/28 and Qwen 38/35/23. Separately labeled supplementary primary outer bounds are Fisher 10.417–15.625% versus Qwen 39.583–60.417%; paired attenuation spans −17.188 to +34.375 percentage points. These reporting-sensitive finite-bank bounds are not finalized primary results or confidence intervals. Canonical Raw/Strict still favor Fisher and are unchanged. Neither the canonical diagnostics nor the partial-identification analysis establishes attenuation of a positive familiar advantage, universal statistical reasoning, or RL-only causation.

See the [scientific synthesis](fisher_r1_adjudicated_synthesis.md) for all six axes, preserved uncertainties, paired motif-stratified endpoint-bootstrap variability, failure mechanisms and evaluation-framework limitations. This is investigator adjudication following AI-assisted review, not independent expert approval. No further inference, training or statistical reference calculations occurred.
