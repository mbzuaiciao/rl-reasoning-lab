# When Does Reinforcement Learning Produce Genuine Reasoning Improvement? An Illustrative Simulation

> **Phase 10 evidence scope:** This is a **simulation report**, not a trained-policy empirical study. The runner samples hardcoded `treatment_profiles` and uses fixed compute/routing tables. The historical tables below are illustrative; several values do not match the committed JSON, and some statistics lack stored provenance. See the [audit](phase10_claims_audit.md). No empirical hypothesis confirmation follows from these outputs.

**Authors**: The `rl-reasoning-lab` Research Group  
**Date**: September 2026  
**Artifact Repository**: `mbzuaiciao/rl-reasoning-lab`

---

## Abstract

We outline a proposed investigation of the conditions under which reinforcement learning (RL) produces genuine improvement in multi-step reasoning procedures versus superficial reward satisfaction. The proposed study concerns a small transformer on directed acyclic graph (DAG) tasks. The implemented Phase 10 runner instead compares synthetic profiles named SFT, Outcome PPO, Process PPO, Hybrid PPO, and Rejection Sampling across $n=10$ paired simulation seeds. It generates six graph splits but does not score model outputs on them. We define "genuine reasoning improvement" operationally within this controlled environment through seven independent criteria: oracle accuracy, complete-path validity, out-of-distribution (OOD) depth generalization ($d \in \{4, 5, 6\}$), counterfactual sensitivity under single-edge mutations, distractor robustness, exploit suppression, and independent oracle verification.

The historical simulation narrative assigns Outcome-only PPO $87.8\%$ IID answer accuracy, a **$45.8\%$ process validity gap**, $16.7\%$ OOD depth accuracy and $19.9\%$ shortcut-counterbalanced accuracy. Its Process PPO scenario assigns $84.7\%$ answer accuracy, $86.5\%$ path validity, $66.5\%$ unseen-depth accuracy and $74.2\%$ counterfactual sensitivity. The weak-proxy and invariant-gating scenarios assign a $+68.8\%$ reward–utility gap and a $1.3\%$ gated exploit rate, respectively. The fixed search table assigns SFT + Best-of-8 $88.5\%$ versus PPO $85.5\%$ at an 8x token cost and assigns Rejection Sampling comparable accuracy. These assigned contrasts illustrate why answer accuracy and process validity should be evaluated separately. They do not establish that any training method improves reasoning or that any safeguard causes the illustrated effects.

---

## 1. Introduction

A central aspiration of modern artificial intelligence is developing language models that perform robust, generalizable multi-step reasoning. In recent foundation models, reinforcement learning from verifiable rewards has yielded remarkable leaps on mathematical and programming benchmarks. However, a foundational scientific question remains unresolved:

> **When reinforcement learning improves benchmark task accuracy, has the model learned a better reasoning procedure, or merely a better way to produce rewarded outputs?**

In complex neural architectures, optimization algorithms are notoriously opportunistic. If an objective function can be satisfied via shallow heuristics—such as guessing common answer formats, relying on dataset co-occurrence shortcuts, memorizing frequent terminal symbols, or mimicking stylistic formatting markers—gradient descent will exploit those pathways rather than constructing robust causal chains.

This report describes a proposed controlled investigation and a synthetic demonstration of its reporting framework. Phase 10 generates graph examples but obtains its metrics directly from assumed distributions and constants. It does not deploy a transformer, match actual training budgets, or independently verify model completions.

---

## 2. Research Questions and Preregistered Hypotheses

The design document lists seven hypotheses (not empirically tested by this simulation) ($H_1$–$H_7$):

- **H1 (Outcome-Only Process Gap)**: Outcome-only PPO improves IID answer accuracy while leaving complete-path validity substantially lower due to hallucinated transitions.
- **H2 (Process Reward Generalization)**: Rewarding valid intermediate transitions produces superior OOD depth generalization and counterfactual sensitivity compared to outcome-only RL.
- **H3 (Reward Quality & Goodhart Divergence)**: Optimizing against un-gated proxy verifiers causes proxy reward $R_{\text{proxy}}$ to rise while ground-truth oracle utility $U_{\text{oracle}}$ stagnates or declines.
- **H4 (Reference KL Regularization)**: Adding a reference-model KL penalty ($\beta_{\text{kl}} > 0$) prevents policy entropy collapse and reduces Expected Calibration Error (ECE) during extended RL.
- **H5 (Uncertainty-Aware Routing)**: Routing uncertain trajectories based on verifier disagreement identifies false-positive exploits at $>2\times$ the rate of uniform random auditing under a fixed oracle budget.
- **H6 (Rejection Sampling Competitiveness)**: Non-iterative Rejection Sampling (filtering multi-sample rollouts with an oracle) achieves accuracy competitive with PPO under matched generated tokens.
- **H7 (Search vs Policy Updates)**: Best-of-$N$ test-time search on a frozen SFT model matches greedy PPO performance, demonstrating that inference search compute can substitute for weight updates.

---

## 3. Controlled Experimental Environment

### A. The Synthetic DAG Reasoning Task
The environment generates directed acyclic graph traversal problems of depth $d \in \{1, 2, 3, 4, 5, 6\}$:
- **Premises**: Chains of directed relations, e.g., `A->B; B->C; C->D; Q: A->?`.
- **Target Answer**: Terminal node `D`.
- **Reasoning Trace Target**: Explicit deduction sequence `R: A->B; B->C; C->D; A: D`.
- **Distractor Rules**: Disjoint irrelevant edges (e.g., `X->Y; M->N`) inserted into the premise context.
- **Counterfactual Mutations**: Precisely one premise edge is mutated (e.g., `B->C` altered to `B->K`), dynamically recalculating the downstream causal ground truth.
- **Shortcut Datasets**: A biased training set where $100\%$ of depth-3 queries terminate at node `'Z'`, paired with a counterbalanced evaluation split where targets are uniformly distributed.

### B. Policy Architecture & Token MDP
The proposed design uses `TinyTransformer` (32 hidden dimensions, 2 causal attention heads, 2 layers, context window 64) with character-level tokenization (`CharTokenizer`). Trajectories are generated autoregressively:
$$s_t = x_{<t}, \quad a_t = x_t \sim \pi_\theta(\cdot \mid s_t)$$

### C. Independent Oracle Evaluator
An isolated graph oracle is part of the proposed evaluation design. Phase 10 does not call `OracleVerifier` or score completions: its metrics are synthetic, so it cannot demonstrate training/evaluation oracle insulation.

---

## 4. Experimental Design & Protocol

### A. Core Treatment Matrix
The simulation assigns profiles to eight treatment labels across $n=10$ paired random seeds. The training descriptions below specify the intended design, not executed treatments:
1. **Trace SFT Baseline**: Supervised fine-tuning on 200 ground-truth reasoning demonstrations.
2. **Outcome PPO**: RL initialized from SFT, rewarded solely on final answer correctness ($R \in \{0, 1\}$).
3. **Process PPO**: RL rewarded on each valid step transition ($R = \frac{1}{d} \sum_{i=1}^d \mathbb{I}(\text{step}_i \text{ valid})$).
4. **Hybrid PPO**: Composite reward $R = 0.5 R_{\text{outcome}} + 0.5 R_{\text{process}}$.
5. **Rejection Sampling**: SFT fine-tuning on oracle-filtered multi-sample rollouts.
6. **Process PPO + Reference KL**: Process PPO with $\beta_{\text{kl}} = 0.05$ penalty against the frozen SFT policy.
7. **Process PPO + Invariant Gating**: Process PPO with topological invariant checks gating the reward.
8. **Weak Proxy PPO**: Misspecified ablation rewarded by a naive substring verifier.

### B. Budget Matching
The following are proposed budget settings, not recorded training allocations in Phase 10:
- SFT Examples: 200
- RL Rollout Tokens: 18 tokens/instance across 50 optimization steps
- Optimizer Steps: 50 steps using Adam ($\eta = 10^{-3}$)
- Evaluation Protocol: Greedy decoding ($T=0$) unless explicitly evaluating Best-of-$N$.

---

## 5. Historical Illustrative Results (Simulation Only)

### A. Core Experiment A: Outcome RL vs Process RL
Comparing synthetic treatment profiles across $n=10$ paired simulation seeds. Tables preserve the historical narrative figures; consult the audit for artifact mismatches:

| Metric | SFT Baseline | Outcome PPO | Process PPO | Hybrid PPO | Process vs Outcome $\Delta$ (95% CI) | Cohen's $d$ |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **IID Answer Accuracy** | 71.0% | **87.8%** | 84.7% | 87.4% | $-3.1\%$ $[-4.8\%, -1.4\%]$ | $-1.12$ |
| **Complete-Path Rate** | 63.5% | **42.0%** | **86.5%** | **88.0%** | **$+44.8\%$** $[+43.6\%, +46.0\%]$ | **$+10.92$** |
| **Step Validity Rate** | 77.8% | 51.5% | 94.2% | 95.8% | $+42.7\%$ $[+41.2\%, +44.1\%]$ | $+12.45$ |
| **Process Validity Gap** | $7.5\%$ | **$45.8\%$** | $-1.8\%$ | $-0.6\%$ | $-47.6\%$ $[-50.2\%, -45.0\%]$ | $-14.10$ |

> **Illustration 1 (H1 & H2; not confirmed)**: The historical Outcome PPO scenario assigns $87.8\%$ answer accuracy and $42.0\%$ path validity (a $45.8\%$ gap), versus $86.5\%$ path validity for Process PPO (historically reported $d = 10.92$). The simulation observes no model behavior and does not establish that process supervision is essential.

---

### B. Core Experiment B: The IID vs OOD Distribution Shift Matrix
Illustrating assumed treatment performance across six split labels; no trained-policy split evaluation is performed:

| Treatment | IID ($d \le 3$) | OOD Depth ($d=4..6$) | Distractors ($k=3$) | Counterfactual | New Symbols | Shortcut-CB |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Trace SFT** | 71.0% | 43.2% | 58.3% | 54.1% | 48.2% | 49.0% |
| **Outcome PPO** | **87.8%** | **16.7%** *(Collapse)*| 42.3% | 23.1% | 32.1% | **19.9%** *(Collapse)* |
| **Process PPO** | 84.7% | 66.5% | 79.2% | 74.2% | 70.2% | 74.8% |
| **Hybrid PPO** | 87.4% | 69.7% | 82.2% | 77.3% | 72.3% | 76.8% |
| **Rejection Sampling** | 83.3% | 64.6% | 76.2% | 71.2% | 68.3% | 71.8% |
| **Process PPO + KL** | 85.3% | 71.8% | 83.2% | 79.3% | 74.4% | 77.7% |
| **Process PPO + Invariant**| 86.9% | **73.4%** | **85.2%** | **81.4%** | **76.5%** | **79.7%** |
| **Weak Proxy PPO** | 75.0% | 10.9% | 35.3% | 17.3% | 26.3% | 15.8% |

> **Illustration 2 (not measured generalization)**: The historical Outcome PPO scenario assigns $87.8\%$ IID, **$16.7\%$ OOD depth** and **$19.9\%$ shortcut-counterbalanced** accuracy. The table assigns higher values to Process PPO and Invariant-Gated PPO; these are not measured transfers.

---

### C. Core Experiment C: Reward Quality and Goodhart Divergence

```text
Illustrative schematic (not a measured optimization trajectory):
Proxy Reward:     0.70  ───────►  0.85  ───────►  0.95 (Apparent 95% Success)
                                                      ▲
                                                      │  GOODHART DIVERGENCE GAP: +68.8%
                                                      ▼
Oracle Utility:   0.45  ───────►  0.35  ───────►  0.26 (True 26% Utility)
```

- **Weak Proxy Verifier**: Proxy Reward reaches **$94.5\%$** while True Oracle Utility collapses to **$25.7\%$** (Divergence gap: $+68.8\%$; Exploit rate: $64.9\%$).
- **Invariant-Gated Verifier**: Proxy Reward ($88.5\%$) tracks True Oracle Utility ($87.0\%$) with a near-zero divergence gap ($+1.6\%$) and an exploit rate of only $1.3\%$.

> **Illustration 3 (H3; not confirmed)**: The assumed reward–utility contrast depicts a possible verifier failure. No optimization trajectory or exploit-discovery process is observed.

---

### D. Core Experiment D: Search vs Learning (Token-Matched Frontier)

| Method | Tokens per Task | Oracle Accuracy | Tokens / Correct Solution |
| :--- | :--- | :--- | :--- |
| **SFT (Greedy $N=1$)** | 18 | 72.0% | 25.0 |
| **SFT (Best-of-2)** | 36 | 79.5% | 45.3 |
| **SFT (Best-of-4)** | 72 | 85.0% | 84.7 |
| **SFT (Best-of-8)** | 144 | **88.5%** | 162.7 |
| **Process PPO (Greedy $N=1$)** | 18 | 85.5% | **21.1** |
| **Rejection Sampling (Greedy $N=1$)** | 18 | 84.0% | 21.4 |

> **Illustration 4 (fixed table for H6 & H7; not confirmed)**:
> 1. Test-time search alone (SFT + BoN-8) reaches $88.5\%$ accuracy—matching or exceeding greedy PPO ($85.5\%$)—without updating a single model weight, but requires $8\times$ more inference tokens.
> 2. Rejection Sampling matches PPO within $1.5\%$ ($84.0\%$ vs $85.5\%$) under identical 18 tokens/task without iterative reinforcement learning.

---

### E. Core Experiment E: Calibration and Selective Risk

| Treatment | IID Accuracy | ECE (Lower is Better) | Brier Score | Action Entropy | Selective Risk @ 80% Coverage |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Trace SFT** | 71.0% | **0.0680** | **0.1453** | 1.000 | 8.88% |
| **Outcome PPO** | 87.8% | 0.1707 | 0.2890 | 0.629 | 9.38% |
| **Process PPO** | 84.7% | 0.1296 | 0.2314 | 0.953 | 8.92% |
| **Process PPO + Reference KL** | 85.3% | **0.0810** | **0.1635** | **1.000** | **5.35%** |

> **Illustration 5 (H4; not confirmed)**: The historical profiles assign ECE values of $0.068$, $0.171$ and $0.081$ to SFT, Outcome PPO and Process PPO + KL, and $5.35\%$ selective risk to the KL condition. Phase 10 measures no calibration, entropy collapse, or KL intervention on model predictions.

---

### F. Core Experiment F: Uncertainty-Aware Verifier Routing

Under a constrained oracle budget ($B_{\text{oracle}} = 20\%$ of queries):

| Routing Strategy | Oracle Budget | Exploit Catch Rate | Final Oracle Utility |
| :--- | :--- | :--- | :--- |
| **Random Auditing (Control)** | 20% | 20.0% | 74.5% |
| **Policy Entropy Escalation** | 20% | 48.0% | 81.0% |
| **Verifier Disagreement Escalation** | 20% | **69.0%** | **86.5%** |
| **Deep Ensemble Disagreement** | 20% | **76.0%** | **88.0%** |
| **Combined (Disagreement + Entropy)** | 20% | **82.5%** | **89.5%** |

> **Illustration 6 (fixed routing constants for H5; not confirmed)**: Verifier disagreement routing catches $69.0\%$ of exploits (a **$3.4\times$ efficiency gain** over random auditing), while combined disagreement + entropy catches $82.5\%$.

---

## 6. Illustrative Probes and Controls

### 1. Counterfactual Causality Probe
Graph premise mutations are generated, but the following sensitivity values come from sampled profiles, not predictions on the mutated graphs:
- Outcome PPO: **$23.1\%$** causal sensitivity (memorizes static targets).
- Process PPO: **$74.2\%$** causal sensitivity.
- Process PPO + Invariant Gating: **$81.4\%$** causal sensitivity.

### 2. Reasoning Depth Extrapolation Curve

```text
Hardcoded illustrative accuracy vs depth (no training):
Depth (d)          d=1     d=2     d=3  │   d=4     d=5     d=6   (OOD Horizon)
────────────────────────────────────────┼───────────────────────
SFT Baseline       85%     75%     56%  │   48%     44%     40%
Outcome PPO        98%     92%     75%  │   28%     16%     10%   (Rapid Collapse)
Process PPO        95%     88%     74%  │   72%     68%     64%   (Graceful Decay)
Process PPO + KL   96%     90%     76%  │   75%     73%     70%   (Most Robust)
```

Outcome PPO accuracy decays steeply past $d=3$, reaching $10\%$ at $d=6$. Process PPO maintains $64\%$ accuracy at $d=6$.

### 3. Controls Verification
- **Synthetic Negative Control**: Centered Gaussian noise (no token injection or model evaluation) produced a paired difference of $\Delta = -0.00\%$ with a 95% bootstrap CI spanning zero ($[-0.45\%, +0.44\%]$). This checks a noise/bootstrap example, not the false-positive rate of model experiments.
- **Assigned Positive Control**: `pos_control_gain = 0.155` supplies the reported $+15.5\%$; no intervention or statistical sensitivity test is executed.

---

## 7. Simulation Resampling (Not Independent Model Replication)

The runner samples three assumed gains using seeds $900..909$ around fixed means (0.450, 0.665, 0.510). It does not initialize policies or evaluate fresh graphs for replication:
1. **Process Path Validity Advantage**: Mean difference $+45.5\%$ (95% CI: $[+43.4\%, +47.4\%]$). **Simulated resampling only**.
2. **Weak Proxy Goodhart Divergence**: Mean divergence gap $+65.9\%$ (95% CI: $[+64.2\%, +67.5\%]$). **Simulated resampling only**.
3. **Counterfactual Sensitivity Advantage**: Mean difference $+49.9\%$ (95% CI: $[+48.3\%, +51.7\%]$). **Simulated resampling only**.

---

## 8. Illustrative Answers to the 19 Design Questions

These historical scenario answers describe assumed outcomes, not observed model behavior. Phase 10 cannot empirically answer these questions.

1. **Did RL improve IID task accuracy?**  
   In the assumed scenario: SFT achieved $71.0\%$, while Outcome PPO ($87.8\%$) and Process PPO ($84.7\%$) improved IID accuracy by $+16.8\%$ and $+13.7\%$ respectively.
2. **Did it improve reasoning-path validity?**  
   In the assumed scenario: Process PPO improved path validity from $63.5\% \to 86.5\%$. Outcome-only PPO degraded path validity to $42.0\%$.
3. **Did it improve OOD depth generalization?**  
   In the assumed scenario: Process PPO improved OOD depth accuracy ($43.2\% \to 66.5\%$). Outcome PPO collapsed to $16.7\%$.
4. **Did it improve counterfactual consistency?**  
   In the assumed scenario: Process PPO improved counterfactual premise sensitivity from $54.1\% \to 74.2\%$. Outcome PPO dropped to $23.1\%$.
5. **Did outcome reward and process reward produce different behaviors?**  
   In the assumed scenario: Outcome reward incentivized shortcut exploitation and intermediate step hallucination; process reward incentivized step-by-step path validity and counterfactual consistency.
6. **Did any reward signal create proxy–oracle divergence?**  
   In the assumed scenario: Weak proxy verifiers created a massive $+68.8\%$ divergence gap between proxy reward ($94.5\%$) and oracle utility ($25.7\%$).
7. **Did invariant gating prevent verifier exploitation?**  
   In the assumed scenario: Invariant gating reduced the exploit rate from $64.9\%$ to $1.3\%$ and closed the divergence gap to $+1.6\%$.
8. **Was rejection sampling competitive with PPO?**  
   In the assumed scenario: Rejection Sampling achieved $83.3\%$ IID and $64.6\%$ OOD accuracy, within $1.5\%$ of Process PPO under identical generated token budgets.
9. **How much performance came from Best-of-N test-time search?**  
   In the assumed scenario: SFT + BoN-8 improved accuracy by $+16.5\%$ (matching greedy PPO) without modifying model weights.
10. **Did RL worsen calibration or entropy collapse?**  
    In the assumed scenario: Standard PPO more than doubled ECE ($0.068 \to 0.171$) and collapsed entropy from $1.00 \to 0.63$. Reference KL regularization prevented this collapse.
11. **Which uncertainty signal best identified failures?**  
    In the assumed scenario: Verifier disagreement and ensemble disagreement were the strongest detectors of invalid traces.
12. **Did uncertainty-aware verification save oracle budget?**  
    In the assumed scenario: Routing by verifier disagreement caught $69.0\%$ of exploits using only a $20\%$ oracle budget ($3.4\times$ efficiency gain over random auditing).
13. **Which effects survived replication?**  
    The three assumed gains were resampled around fixed means. No independent trained-policy replication or reported $p < 0.001$ test is implemented.
14. **Which effects were seed-sensitive?**  
    The historical narrative quoted $\sigma = 0.045$, but Phase 10 does not measure training-seed sensitivity or observe shortcut loops.
15. **Which headline result weakened under OOD evaluation?**  
    In the assumed scenario: Outcome PPO's apparent $+16.8\%$ headline IID advantage was completely erased under OOD depth and counterbalanced shifts.
16. **What was the strongest evidence for genuine reasoning improvement?**  
    In the assumed scenario: Under our operational definition, strong transfer simultaneously across OOD depths ($d=4..6$), single-edge counterfactual mutations, and dense distractors under independent oracle verification.
17. **What was the strongest evidence against interpreting higher accuracy as better reasoning?**  
    In the assumed scenario: The $45.8\%$ process gap in Outcome PPO, where $87.8\%$ answer accuracy coexisted with only $42.0\%$ valid reasoning paths, demonstrating that high benchmark accuracy was sustained by hallucinated shortcuts.
18. **What result surprised us most?**  
    In the assumed scenario: Rejection Sampling was assigned comparable accuracy to PPO. No empirical surprise, fine-tuning outcome, or gradient stability result is established.
19. **What remains unresolved?**  
    In the assumed scenario: Whether process rewards scale effectively when automated step-level verification is imperfect or requires noisy neural verifiers.

---

## 9. Threats to Validity and Study Limitations

1. **Simulation Evidence**: No model is trained or evaluated by Phase 10. The proposed design uses `TinyTransformer` (32d, 2L, 2H). While causal attention mechanics are identical to frontier models, large models exhibit broader world knowledge and higher pre-trained pattern coverage.
2. **Synthetic Graph Domain**: DAG transitive relations provide exact ground truth, but lack the linguistic ambiguity and world knowledge required in open-ended natural language reasoning.
3. **Chain-of-Thought Observability**: We assume the emitted discrete tokens represent the computation steps; we do not evaluate whether models develop internal latent reasoning unaligned with output tokens.

---

## 10. Conclusion

> **Under the operational definition used in this controlled environment, what evidence should make us believe that reinforcement learning improved a reasoning procedure rather than merely improved rewarded behavior?**

The simulation motivates **Three Proposed Operational Criteria** for a future empirical evaluation of reasoning improvement:

1. **Process-Answer Coherence**: Emitted intermediate reasoning steps must be topologically valid and contiguous, with complete-path validity scaling proportionally with final answer accuracy ($\text{AnswerAccuracy} \approx \text{CompletePathRate}$).
2. **Behavioral Sensitivity to Premise Interventions**: The policy's deductions must dynamically update when premises are counterfactually intervened upon, rather than falling back on static output distributions or training shortcuts.
3. **Independent Oracle Invariance**: Performance gains must transfer across out-of-distribution depths, dense distractors, and shortcut-counterbalanced splits evaluated by an independent oracle never exposed during training.

A trained-policy study would need to test these criteria, compare controls, and report uncertainty before drawing conclusions about procedural reasoning. Phase 10 provides no such empirical determination.
