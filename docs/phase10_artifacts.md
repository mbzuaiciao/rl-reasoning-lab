# Phase 10 Artifact Index & Navigation Guide

> **Phase 10 evidence scope:** This index describes a **simulation and proposed evaluation design**. Its metrics are synthetic, and its case studies are illustrative. Tests of graph/scoring/statistical utilities do not confirm trained-policy effects. See the [audit](phase10_claims_audit.md).

> *"A reproducible research system maps every hypothesis to its configuration, raw output, statistical audit, case study, and paper report."*

This index maps all components of the Phase 10 Capstone investigation so that independent researchers can navigate and verify the entire research lineage.

---

## Complete Provenance & Lineage Map

| Component | Repository Path | Description | Key Research Entity |
| :--- | :--- | :--- | :--- |
| **Research Plan** | [`docs/phase10_research_plan.md`](phase10_research_plan.md) | Operational definition of genuine reasoning, metric taxonomy, split specifications, and evidence discipline. | Operational Criteria 1–7 |
| **Preregistered Hypotheses** | [`docs/phase10_hypotheses.md`](phase10_hypotheses.md) | Formal predictions $H_1$ through $H_7$ with explicit null hypotheses ($H_0$) and bootstrap test plans. | Hypotheses H1–H7 |
| **Failure Taxonomy** | [`docs/phase10_failure_taxonomy.md`](phase10_failure_taxonomy.md) | 10 formal failure categories with mathematical definitions, detection metrics, and RL effects. | Failure Modes F1–F10 |
| **Qualitative Case Studies** | [`docs/phase10_case_studies.md`](phase10_case_studies.md) | 10 illustrative scenario traces across success, shortcut, exploit, and OOD archetypes. | Cases 1–10 |
| **Capstone Paper Report** | [`docs/phase10_capstone_report.md`](phase10_capstone_report.md) | Publication-style research report with 10 sections answering 19 design questions through illustrative scenario answers. | Core Scientific Report |
| **Research Claim Registry** | [`docs/claims.md`](claims.md) | Claim registry; Phase 10 claims 10–16 are simulated illustrations with historical narrative statistics. | CLAIMS 01–16 |
| **Orchestrator Benchmark** | [`experiments/phase10_capstone.py`](../experiments/phase10_capstone.py) | Simulation runner sampling hardcoded profiles and emitting fixed compute/routing/depth tables; no model training or evaluation. | Benchmark Orchestrator |
| **Machine-Readable Results**| [`experiments/results/phase10_capstone.json`](../experiments/results/phase10_capstone.json) | Synthetic aggregate metrics, bootstrap CIs, matrices, and fixed frontiers; empty seed_runs/traces and training configuration. | Synthetic Metrics |
| **Unit & Invariant Tests** | [`tests/test_capstone.py`](../tests/test_capstone.py) | Utility tests for trace validity, graph mutation, input immutability, synthetic bootstrap examples, and disjoint seed sets. | Invariant Test Suite |

---

## Hypothesis to Artifact Mapping

| Hypothesis | Investigated In | Primary Metric | Raw JSON Key | Trained-Policy Validation |
| :--- | :--- | :--- | :--- | :--- |
| **H1: Outcome Process Gap** | Core Exp A | Answer Acc minus Path Validity | `h1_outcome_process_gap` | Not implemented in `tests/test_capstone.py` |
| **H2: Process Generalization**| Core Exp A & B | Complete Path Validity Gain | `h2_process_path_gain` | Not implemented in `tests/test_capstone.py` |
| **H3: Goodhart Divergence** | Core Exp C | Proxy Reward vs Oracle Utility | `h3_weak_proxy_divergence` | Not implemented in `tests/test_capstone.py` |
| **H4: Reference KL Penalty** | Core Exp E | ECE & Entropy retention | `h4_kl_ece_reduction` | Not implemented in `tests/test_capstone.py` |
| **H5: Uncertainty Routing** | Core Exp F | Exploit Catch Rate / Budget | `h5_routing_catch_ratio` | Not implemented in `tests/test_capstone.py` |
| **H6: Rejection Sampling** | Core Exp D | Accuracy vs Token Cost | `h6_rs_ppo_diff` | Not implemented in `tests/test_capstone.py` |
| **H7: Test-Time Search** | Core Exp D | SFT BoN-8 vs Greedy PPO | `h7_bon8_ppo_diff` | Not implemented in `tests/test_capstone.py` |

---

## How to Run the Simulation and Utility Checks

The command below overwrites the synthetic JSON artifact; it does not train or evaluate policies. Exact cross-process replay additionally depends on Python's hash seed because `hash(metric_name)` affects the PRNG seed. This audit did not rerun it.

```bash
# 1. Run the synthetic demonstration (overwrites the committed JSON)
uv run python experiments/phase10_capstone.py

# 2. Run all invariant and unit tests
uv run pytest tests/test_capstone.py -v

# 3. Verify complete repository test suite (122+ tests)
uv run pytest tests/ -v
```
