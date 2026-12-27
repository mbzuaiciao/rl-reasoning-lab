# Learner-Friendly Companion Reading Path

These four companion guides make the repository's core practical RL concepts approachable from first principles while keeping the [nine original tutorials](../01_rl_first_principles.md), [research reports](../../docs/research_summary.md), and [claim registry](../../docs/claims.md) as the technical source of truth.

## Recommended study order

1. **Prerequisites (read briefly first):**
   - [Tutorial 01: RL from First Principles](../01_rl_first_principles.md) — MDPs, returns, Bellman intuition.
   - [Tutorial 02: Policy Gradients](../02_policy_gradients.md) — score-function gradient, baselines, and GAE.
2. **[Guide 03: Learning PPO](03_ppo_learning_guide.md)** — why reusing rollouts shifts the distribution, ratio clipping, approximate KL, clip fraction, and GAE/buffer gradient boundaries (`tutorials/03_ppo.md` companion).
3. **[Guide 04: Language Models as Policies](04_language_models_as_policies_learning_guide.md)** — mapping a character-level prompt/completion to states, actions, causal masking, action masks, SFT warm-start, and frozen $\pi_{\text{ref}}$ vs. $\pi_{\theta_{\text{old}}}$ (`tutorials/04_language_models_as_policies.md` companion).
4. **[Guide 05: RL for Multi-Step Reasoning](05_rl_for_reasoning_learning_guide.md)** — `GraphTraversalTask`, terminal correctness vs. path validity, outcome vs. process credit assignment, data splits, rejection sampling vs. RL, and emitted traces vs. hidden computation (`tutorials/05_rl_for_reasoning.md` companion).
5. **[Guide 06: Rewards and Verifiers](06_rewards_and_verifiers_learning_guide.md)** — proxy misspecification, Goodhart regimes, invariant gates, and the real CPU-only [field-reward retrospective](../../docs/field_reward_retrospective.md) stop decision (`tutorials/06_rewards_and_verifiers.md` companion).
6. **Continue the technical curriculum:**
   - [Tutorial 07: Uncertainty & Calibration](../07_uncertainty_and_calibration.md)
   - [Tutorial 08: Experimental Science](../08_experimental_science.md)
   - [Tutorial 09: Research Engineering](../09_research_engineering.md)

## Research integrity note

Phase 10 capstone figures in this repository are **simulated illustrations** using fixed treatment profiles rather than measured RL policy behavior (see [Phase 10 Claims Audit](../../docs/phase10_claims_audit.md)). Each guide separates code-verified mechanics and CPU-reproducible diagnostics from simulated scenarios and historical figures.
