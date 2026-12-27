# `rl-reasoning-lab`

> **Phase 10 evidence scope:** The Phase 10 capstone is a **simulation** using hardcoded treatment profiles and sampled metric distributions. It does not train or evaluate policies. The headline figures below are historical illustrations, not measured model behavior. See the [claims audit](docs/phase10_claims_audit.md) for implementation evidence and discrepancies with the committed JSON. Separate model experiments are linked below.

> **An inspectable, first-principles research laboratory investigating when reinforcement learning produces genuine multi-step reasoning improvement versus reward exploitation.**

[![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Tests Passing](https://img.shields.io/badge/tests-128%20passing-brightgreen.svg)]()
[![Reproducibility](https://img.shields.io/badge/reproducibility-audited-success.svg)](docs/claims.md)

---

## 1. Central Research Question

Modern foundation models show dramatic accuracy gains on benchmark suites when fine-tuned with reinforcement learning against automated verifiers. However, benchmark accuracy is an aggregate terminal metric that conflates two fundamentally different phenomena:

> **When reinforcement learning improves benchmark accuracy, under what empirical conditions has the policy learned a better multi-step reasoning procedure, rather than merely a better way to produce rewarded outputs?**

`rl-reasoning-lab` investigates this question within a controlled, fully inspectable laboratory. By eliminating the confounding factors of web-scale pre-training, opaque RLHF libraries, and black-box LLM APIs, every component—token probabilities, attention matrices, intermediate deduction steps, environment rewards, verifier blind spots, and non-parametric bootstrap confidence intervals—is inspectable from first principles.

---

## 2. Core Research Navigation

| Document | Description | Reading Time |
| :--- | :--- | :---: |
| [`frontend/`](frontend/README.md) | **Interactive Research Frontend**: Apple-inspired reader for all 9 tutorials, results explorer, and interactive teaching demos. | Live Web |
| [`docs/research_summary.md`](docs/research_summary.md) | **Executive Research Brief**: Phase 10 simulation illustrations, evidence boundaries, and separate Fisher-R1 updates. | ~5 min |
| [`docs/phase10_capstone_report.md`](docs/phase10_capstone_report.md) | **Simulation Report**: Illustrative treatment matrices, proposed experimental design, and 19 scenario questions. | ~20 min |
| [`docs/claims.md`](docs/claims.md) | **Canonical Claim Registry**: CLAIM-01 to CLAIM-16; Phase 10 entries (10–16) are simulated illustrations, not empirical confirmations. | ~10 min |
| [`docs/phase10_research_plan.md`](docs/phase10_research_plan.md) | **Research Design & Preregistration**: Operational definitions of reasoning improvement, 7 criteria, and metric specifications. | ~10 min |
| [`docs/phase10_hypotheses.md`](docs/phase10_hypotheses.md) | **Preregistered Hypotheses (H1–H7)**: Directional predictions, explicit nulls ($H_0$), and falsification thresholds. | ~8 min |
| [`docs/phase10_failure_taxonomy.md`](docs/phase10_failure_taxonomy.md) | **Illustrative Failure Taxonomy**: 10 error modes with token-level examples and proposed diagnostic probes. | ~10 min |
| [`docs/phase10_case_studies.md`](docs/phase10_case_studies.md) | **Illustrative Case Studies**: 10 scenario traces; no recorded Phase 10 policy trajectories. | ~10 min |
| [`docs/follow_on_research.md`](docs/follow_on_research.md) | **Follow-On Research Agenda**: Evaluation of candidate directions and concrete protocol for the Compute Frontier of reasoning. | ~8 min |
| [`docs/fisher_r1_scored_report.md`](docs/fisher_r1_scored_report.md) | **Fisher-R1 Scored Experiment**: All 192 trajectories complete within budget; canonical diagnostics available, blinded response adjudication and primary validity results pending. | ~10 min |
| [`docs/fisher_r1_research_audit.md`](docs/fisher_r1_research_audit.md) | **Fisher-R1 Research Audit**: Public artifacts, method overlap, generalization evidence, novelty, and a proposed inference-only pilot; no execution. | ~15 min |
| [`docs/outcome_rl_evidence_design.md`](docs/outcome_rl_evidence_design.md) | **Outcome RL and Statistical Evidence**: Design-only A/B feasibility recommendation, deferred verified-reward arm, metrics, compute estimates and stopping rules; investigator review required. | ~12 min |
| [`docs/statistical_verifier_qualification.md`](docs/statistical_verifier_qualification.md) | **Statistical Verifier Qualification**: CPU-only pooled/paired t references, approved independent D/E/F scoring, R comparisons and adversarial checks; no model or training work. | ~7 min |
| [`docs/fisher_r1_dataset_preparation.md`](docs/fisher_r1_dataset_preparation.md) | **Fisher-R1 CPU Dataset**: Frozen 96-task candidate, independent R/Python checks, attenuation contrasts, and pending statistical review; no inference. | ~8 min |
| [`docs/fisher_r1_evaluation_contract_v2.md`](docs/fisher_r1_evaluation_contract_v2.md) | **Fisher-R1 Contract v2**: Admissible alternatives, separate validity/compliance axes, frozen scoring semantics; human approval pending. | ~8 min |
| [`docs/exp13_code_repair_report.md`](docs/exp13_code_repair_report.md) | **Experiment 13**: Training-free feasibility pilot for public test feedback in Python code repair. | ~3 min |
| [`docs/exp14_model_selection_report.md`](docs/exp14_model_selection_report.md) | **Experiment 14**: Cached-model inventory and bounded local Python repair comparison. | ~4 min |
| [`docs/exp15_repair_report.md`](docs/exp15_repair_report.md) | **Experiment 15**: Frozen local pilot for code-repair difficulty and public-test feedback. | ~3 min |
| [`docs/exp16_token_cap_report.md`](docs/exp16_token_cap_report.md) | **Experiment 16**: Paired diagnostic of the output-token cap for Qwen3.5-4B code repair. | ~3 min |
| [`docs/exp17_public_feedback_report.md`](docs/exp17_public_feedback_report.md) | **Experiment 17**: Paired code-repair revisions with and without public-test feedback. | ~3 min |
| [`docs/exp18_graph_navigation_report.md`](docs/exp18_graph_navigation_report.md) | **Experiment 18**: Paired graph navigation with and without stepwise progress feedback. | ~3 min |
| [`docs/exp20c_report.md`](docs/exp20c_report.md) | **Experiment 20C**: Approved retry terminated at bootstrap before inference; BLOCKED, 7.82 GPU-seconds consumed; no further retry. | ~4 min |
| [`docs/exp20b_report.md`](docs/exp20b_report.md) | **Experiment 20B**: Cache reuse verified; CPU runtime preflight BLOCKED by the production-budget projection. | ~4 min |
| [`docs/exp20_stage1_report.md`](docs/exp20_stage1_report.md) | **Experiment 20**: Bounded SmolLM3-3B Stage 1 is INCONCLUSIVE at the deadline (19/192 responses, 2/24 groups); no training. | ~4 min |
| [`docs/exp19_partial_navigation_report.md`](docs/exp19_partial_navigation_report.md) | **Experiment 19**: Frozen paired navigation with hidden topology and truthful progress feedback. | ~3 min |

---

## 3. Phase 10 Simulated Illustrations

The following figures are retained from the original Phase 10 narrative as **historical illustrative values**. The runner uses $n=10$ paired simulation seeds, not training seeds. Bootstrap intervals describe sampled synthetic metrics; they do not establish learned behavior. Some narrative values and effect sizes do not match or are absent from the [committed JSON](experiments/results/phase10_capstone.json); the [audit](docs/phase10_claims_audit.md) records those differences.

1. **Simulated Outcome PPO Process Gap ($45.8\%$)**: The historical narrative pairs $87.8\%$ IID answer accuracy with $42.0\%$ complete-path validity (95% CI: $[+42.7\%, +49.5\%]$), $16.7\%$ OOD depth accuracy, and $19.9\%$ shortcut-counterbalanced accuracy. These illustrate a possible accuracy–validity gap ([CLAIM-10](docs/claims.md#claim-10-outcome-only-rl-induces-a-severe-process-gap)).
2. **Simulated Process PPO Generalization**: The narrative assigns $84.7\%$ answer accuracy, $86.5\%$ path validity, a $+44.8\%$ path advantage ($d = 10.92$ as historically reported), $66.5\%$ OOD depth accuracy, and $74.2\%$ counterfactual accuracy. The treatment profiles encode these differences; no policy transfer is measured ([CLAIM-11](docs/claims.md#claim-11-process-supervision-enables-ood-depth-and-counterfactual-generalization)).
3. **Illustrative Goodhart Divergence and Invariant Gating**: Historical figures of $94.5\%$ proxy reward, $25.7\%$ oracle utility, a $+68.8\%$ gap, and exploit rates of $64.9\%$ versus $1.3\%$ ($d = +18.20$ as historically reported) illustrate the intended contrast. They do not measure discovered exploits or the causal effect of gating ([CLAIM-12](docs/claims.md#claim-12-un-gated-proxy-verifiers-trigger-catastrophic-goodhart-divergence), [CLAIM-13](docs/claims.md#claim-13-invariant-gating-suppresses-proxy-exploitation)).
4. **Simulated Rejection Sampling Comparison**: The narrative reports $83.3\%$ IID and $64.6\%$ OOD accuracy, within $1.5\%$ of Process PPO. Phase 10 performs no rollout filtering, fine-tuning, or gradient-instability comparison. Separately, its fixed compute table assigns Best-of-8 $88.5\%$ versus PPO $85.5\%$ at 144 versus 18 tokens/task ([CLAIM-16](docs/claims.md#claim-16-test-time-search-matches-policy-rl-under-8x-token-cost)).
5. **Illustrative Selective Auditing**: The hardcoded routing table assigns verifier disagreement a $69.0\%$ exploit catch rate versus $48.0\%$ for entropy and $20.0\%$ for random auditing under a $20\%$ oracle budget ($3.4\times$ rounded efficiency; $d = +7.80$ was reported in the narrative but is not computed by the runner). No routing performance or post-RL confidence collapse is measured ([CLAIM-15](docs/claims.md#claim-15-verifier-disagreement-escalation-improves-audit-efficiency)).

---

## 4. Threats to Validity and Study Limitations

1. **Evidence Source**: Phase 10 generates synthetic metrics without a model, optimizer, rollouts, or oracle-scored completions. The repository separately implements a 2-layer autoregressive causal transformer (`TinyTransformer`, 64-dim hidden state, 2 attention heads). While causal attention, softmax parameterizations, and policy gradient dynamics match frontier foundation models, this architecture does not capture massive pre-trained world knowledge.
2. **Synthetic Graph Traversal Domain**: Reasoning tasks are defined over directed acyclic graphs ($|V|=8$). This provides exact, mathematically un-corrupted ground truth for every step, but lacks the semantic nuance and polysemy of natural language text.
3. **Chain-of-Thought Observability**: We assume the emitted discrete token trace represents the computational deduction. In heavily overparameterized models, internal latent reasoning representations may decouple from generated tokens.
4. **Verifier Availability**: Step-level process supervision requires verifiable domain transition rules. In open-ended domains lacking formal semantics, step verifiers must themselves be learned, introducing second-order Goodhart vulnerabilities.

---

## 5. Curriculum and Repository Lineage

### Learner-Friendly Companion Reading Path (Recommended Entry Point)

New to RL for language-model reasoning? Start with the four step-by-step companion guides in [`tutorials/guides/`](tutorials/guides/README.md). Each guide starts from a concrete problem, gives a numbered algorithm map before equations, traces one worked example through the actual code and tensor shapes, unpacks compact Python into explicit loops, and includes active-recall checkpoints:

1. *Prerequisites*: Skim [`tutorials/01_rl_first_principles.md`](tutorials/01_rl_first_principles.md) and [`tutorials/02_policy_gradients.md`](tutorials/02_policy_gradients.md).
2. **[Guide 03 — PPO](tutorials/guides/03_ppo_learning_guide.md)**: Distribution mismatch, probability ratios, four-case clipping, `approx_kl`, and GAE/buffer boundaries.
3. **[Guide 04 — Language Models as Policies](tutorials/guides/04_language_models_as_policies_learning_guide.md)**: Token MDPs, causal masking, action masks, SFT warm-start, and frozen $\pi_{\text{ref}}$ vs. $\pi_{\theta_{\text{old}}}$.
4. **[Guide 05 — RL for Multi-Step Reasoning](tutorials/guides/05_rl_for_reasoning_learning_guide.md)**: Graph traversal traces, process vs. outcome credit, splits, and rejection sampling vs. PPO.
5. **[Guide 06 — Rewards and Verifiers](tutorials/guides/06_rewards_and_verifiers_learning_guide.md)**: Goodhart failures, invariant gates, and the CPU-only [field-reward retrospective](docs/field_reward_retrospective.md) stop decision.
6. *Continue*: [`tutorials/07_uncertainty_and_calibration.md`](tutorials/07_uncertainty_and_calibration.md), [`tutorials/08_experimental_science.md`](tutorials/08_experimental_science.md), and [`tutorials/09_research_engineering.md`](tutorials/09_research_engineering.md).

The research capstone in Phase 10 rests on a cumulative 10-phase experimental curriculum built from first principles:

| Phase | Scientific & Algorithmic Domain | Key Theoretical Insights | Tutorials & Code |
| :--- | :--- | :--- | :--- |
| **Phase 1** | **RL Foundations** | Bellman equations, dynamic programming, TD learning, Q-learning on discrete MDPs. | [`tutorials/01_rl_first_principles.md`](tutorials/01_rl_first_principles.md) |
| **Phase 2** | **Policy Gradients** | Likelihood ratio derivation, score function, baseline variance reduction ($d=-10.55$), GAE. | [`tutorials/02_policy_gradients.md`](tutorials/02_policy_gradients.md) |
| **Phase 3** | **PPO Foundations** | Importance sampling, clipped surrogate objective, empirical KL bounds, trust-region drift. | [`tutorials/03_ppo.md`](tutorials/03_ppo.md) |
| **Phase 4** | **LM Policy Optimization** | Autoregressive token MDP, causal transformer, SFT warm-start, reference KL regularization. | [`tutorials/04_language_models_as_policies.md`](tutorials/04_language_models_as_policies.md) |
| **Phase 5** | **RL for Reasoning** | Symbolic graph reasoning, step vs outcome rewards, credit assignment, Rejection Sampling. | [`tutorials/05_rl_for_reasoning.md`](tutorials/05_rl_for_reasoning.md) |
| **Phase 6** | **Rewards & Verifiers** | Goodhart divergence, heuristic proxy failure, verifier ensembles, topological invariant gates. | [`tutorials/06_rewards_and_verifiers.md`](tutorials/06_rewards_and_verifiers.md) |
| **Phase 7** | **Uncertainty & Calibration** | Optimization-induced overconfidence, ECE, selective prediction risk, epistemic ensembles. | [`tutorials/07_uncertainty_and_calibration.md`](tutorials/07_uncertainty_and_calibration.md) |
| **Phase 8** | **Experimental Science** | Seed sensitivity, best-seed bias, bootstrap CIs, paired tests, multiple testing correction. | [`tutorials/08_experimental_science.md`](tutorials/08_experimental_science.md) |
| **Phase 9** | **Research Engineering** | Atomic checkpoints, PRNG state isolation, fail-fast boundary validation, gradient forensics. | [`tutorials/09_research_engineering.md`](tutorials/09_research_engineering.md) |
| **Phase 10** | **Integrated Research Capstone** | Simulation of proposed reasoning metrics and reward-exploitation contrasts. | [`docs/phase10_capstone_report.md`](docs/phase10_capstone_report.md) |

---

## 6. Reproducibility & Quickstart

The Phase 10 runner generates synthetic metrics in seconds. It uses Python's process-dependent `hash(metric_name)` in its random seeds, so fixed numeric seeds alone do not ensure identical outputs across processes. It does not reproduce trained-model results.

### Environment Setup
```bash
# Clone the repository
git clone https://github.com/mbzuaiciao/rl-reasoning-lab.git
cd rl-reasoning-lab

# Set up virtual environment using uv
uv venv
source .venv/bin/activate
uv pip install -e ".[dev]"
```

### Run the Phase 10 Simulation
```bash
# Generate synthetic demonstration metrics (overwrites experiments/results/phase10_capstone.json)
python experiments/phase10_capstone.py
```

### Run Full Test Suite (128 Passing Tests)
```bash
pytest tests/ -v
```

### Run Linter and Formatting Checks
```bash
ruff check .
ruff format --check .
```

### Launch Interactive Research Frontend
```bash
cd frontend
npm install
npm run dev     # Starts local server at http://localhost:4321
npm test        # Runs frontend integrity & contract tests
npm run build   # Builds standalone static production site (dist/)
```
