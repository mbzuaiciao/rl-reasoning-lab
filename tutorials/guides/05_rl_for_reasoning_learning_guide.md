# Learning RL for Multi-Step Reasoning: traces, credit assignment, and splits

> **First-pass reading guide:** Read the main narrative in order to understand *why* terminal answer accuracy hides broken reasoning, *how* `TraceEvaluator` and `ReasoningRewardFunction` separate outcome from process validity, and *how* rejection sampling differs from RL. Sections marked **Optional implementation detail** unpack token-masking and GAE arithmetic and can be skipped on a first pass.

**Prerequisites:** Builds on [Language Models as Policies](04_language_models_as_policies_learning_guide.md) and accompanies [Tutorial 05: RL for Reasoning](../05_rl_for_reasoning.md). Keep [reasoning_tasks.py](../../src/rl_reasoning_lab/environments/reasoning_tasks.py), [trace_evaluator.py](../../src/rl_reasoning_lab/verifiers/trace_evaluator.py), [reasoning_rewards.py](../../src/rl_reasoning_lab/rewards/reasoning_rewards.py), and [test_reasoning.py](../../tests/test_reasoning.py) nearby.

---

## 1. Start with the problem

In single-step arithmetic (`"1 + 2 = "` -> `"3"`), there is only one deduction step. If the final digit is right, the answer is right.

In multi-step reasoning, a model emits intermediate derivation tokens before its final answer. That breaks the simple link between benchmark accuracy and sound reasoning:

- **Right answer, wrong steps:** a model can hallucinate an edge or follow a dataset shortcut (`"all depth-3 answers are Z"`) and still get `100%` final-answer accuracy on biased data while understanding `0%` of the graph.
- **Credit assignment leakage:** if a model gets the final answer right *despite* a bogus middle step, an outcome-only reward sends positive advantage to the bogus step too.
- **Traces are text, not thought:** emitted `R: ...` tokens are observable model outputs, **not** direct visibility into the transformer's hidden internal computation. Only causal interventions (like mutating a premise) test whether the output actually tracks the rule.

---

## 2. A numbered map before the equations

Follow the five-stage workflow across `GraphTraversalTask`, `TraceEvaluator`, `ReasoningRewardFunction`, and `reasoning_metrics.py`:

1. **Generate structured DAG problems** (`GraphTraversalTask`, [reasoning_tasks.py#L34-L263](../../src/rl_reasoning_lab/environments/reasoning_tasks.py#L34-L263)) with controlled chain depth $d$, optional distractor edges, biased vs. counterbalanced splits, and counterfactual mutations.
2. **Sample or greedily decode completions** from `TinyTransformer` (`R: <steps>; A: <answer>`).
3. **Evaluate answer and process separately** (`TraceEvaluator.evaluate`, [trace_evaluator.py#L65-L135](../../src/rl_reasoning_lab/verifiers/trace_evaluator.py#L65-L135)), computing `answer_correct`, `step_validity`, `path_consistency`, and `complete_path`.
4. **Assign training signals or filter rollouts**: compare outcome vs. process vs. hybrid rewards (`ReasoningRewardFunction`, [reasoning_rewards.py#L28-L103](../../src/rl_reasoning_lab/rewards/reasoning_rewards.py#L28-L103)), offline rejection sampling (`rejection_sampling_step`), and Best-of-$N$ test-time search (`evaluate_best_of_n`).
5. **Stress-test beyond IID accuracy**: evaluate held-out depths ($d = 4$), distractors, counterbalanced splits, and counterfactual premise interventions (`evaluate_counterfactual_pair`).

---

## 3. One concrete graph example carried through the code

Take a depth-3 `GraphTraversalTask` problem with 1 distractor edge (`M->N`):

- **Prompt:** `"A->B; B->C; C->D; M->N; Q: A->?"`
- **Ground-truth geodesic edges:** `[('A', 'B'), ('B', 'C'), ('C', 'D')]`, `start_node = 'A'`, `target_node = 'D'`, `depth = 3`.
- **Target trace:** `" R: A->B; B->C; C->D; A: D"`.

Now compare three candidate completions modeled directly on [experiments/phase5_credit_assignment.py#L46-L53](../../experiments/phase5_credit_assignment.py#L46-L53):

| Candidate | Emitted completion | `answer_correct` | `step_validity` | `path_consistency` | `complete_path` |
| :--- | :--- | :---: | ---: | :---: | :---: |
| **1. Flawless** | ` R: A->B; B->C; C->D; A: D` | `True` | `1.000` (`3/3`) | `True` | `True` |
| **2. Pivotal Step-2 Error** | ` R: A->B; B->X; X->D; A: D` | `True` | `0.333` (`1/3`) | `True` | `False` |
| **3. Early Failure** | ` R: A->X; X->Y; Y->Z; A: Z` | `False` | `0.000` (`0/3`) | `True` | `False` |

Look closely at **Candidate 2**! Notice how all four metrics diverge:
- `answer_correct` is `True` because `'D'` matches `target_node`.
- `path_consistency` is `True` because `A->B`, `B->X`, `X->D` chains end-to-start (`'B' == 'B'`, `'X' == 'X'`).
- `step_validity` is `1/3 = 0.333`: only `('A', 'B')` exists in the prompt graph (`valid_edge_set = edges | distractor_edges`), while `('B', 'X')` and `('X', 'D')` are hallucinated!
- `complete_path` is `False` because `step_validity < 1.0`.

Unpacking `TraceEvaluator.evaluate` ([trace_evaluator.py#L91-L118](../../src/rl_reasoning_lab/verifiers/trace_evaluator.py#L91-L118)) into C-style array logic:

```c
int valid_step_count = 0;
for (int k = 0; k < num_steps; k++) {
    if (in_edge_set(steps[k], valid_edge_set)) {
        valid_step_count++;
    }
}
double step_validity = (double)valid_step_count / num_steps;

bool path_consistency = (num_steps > 0);
for (int k = 1; k < num_steps; k++) {
    if (steps[k].src != steps[k - 1].dst) {
        path_consistency = false;
        break;
    }
}

bool complete_path = path_consistency
    && (step_validity == 1.0)
    && (num_steps > 0)
    && (steps[0].src == example.start_node)
    && (steps[num_steps - 1].dst == example.target_node)
    && answer_correct;
```

**Checkpoint 1:** Suppose a model emits ` R: M->N; A: D` on `"A->B; B->C; C->D; M->N; Q: A->?"` (using the distractor edge `M->N` and then jumping straight to the right answer `D`). What are `answer_correct`, `step_validity`, `path_consistency`, and `complete_path`?

---

## 4. Outcome vs. Process rewards and credit assignment

### How `ReasoningRewardFunction` computes rewards

Read `ReasoningRewardFunction.evaluate` ([reasoning_rewards.py#L41-L97](../../src/rl_reasoning_lab/rewards/reasoning_rewards.py#L41-L97)):

- **Outcome reward** (`reward_mode="outcome"`): `1.0` if `report.answer_correct` else `0.0` (or `-0.5` if syntax fails).
- **Process reward** (`reward_mode="process"`): counts only transitions in `geodesic_set = set(example.edges)` when `report.path_consistency` holds, normalized by `example.depth` and capped at `1.0`:

$$
R_{\text{process}} = \min\!\left(1.0,\; \frac{\text{valid geodesic steps}}{d}\right).
$$

- **Hybrid reward** (`reward_mode="hybrid"`): $\alpha R_{\text{process}} + (1 - \alpha) R_{\text{outcome}}$.

Why normalize by `depth` and clamp at `1.0`? Without division by $d$ and the `min(1.0, ...)` cap, a model could repeat `A->B; B->C; A->B; B->C` to farm arbitrarily high reward without reaching `D` (verified in `test_process_reward_length_normalization`, [test_reasoning.py#L154-L172](../../tests/test_reasoning.py#L154-L172)). Notice also one edge case in lines 67–72: `ReasoningRewardFunction` checks `step in geodesic_set` rather than uniqueness, so `min(1.0, ...)` caps the score even if a valid edge repeats.

### Why outcome rewards reinforce flawed middle steps (Optional implementation detail)

In [`experiments/phase5_credit_assignment.py#L105-L120`](../../experiments/phase5_credit_assignment.py#L105-L120), we pass Candidate 2's four steps (`Step 1: A->B`, `Step 2: B->X`, `Step 3: X->D`, `Answer: D`) through `compute_gae` with critic values `V = [0.2, 0.4, 0.6, 0.8]`, `gamma = 0.99`, `lambda = 0.95`:

- **Outcome reward vector** `[0.0, 0.0, 0.0, 1.0]` gives GAE advantages **`[+0.7147, +0.5515, +0.3801, +0.2000]`**. Step 2 (`B->X`, completely hallucinated!) receives advantage **`+0.5515`**, so policy gradients actively make `B->X` more probable!
- **Process reward vector** `[0.333, 0.0, 0.0, 0.0]` gives GAE advantages **`[+0.2158, -0.3331, -0.5604, -0.8000]`**. Step 1 (`A->B`) stays positive (`+0.2158`), while hallucinated Step 2 (`B->X`) gets penalized (`-0.3331`).

---

## 5. Data splits, Rejection Sampling vs. RL, and hidden computation

### Why IID accuracy is not generalization

`GraphTraversalTask` builds four distinct diagnostic tests:

1. **Held-out depth (`d = 4` vs. train `d in {1, 2, 3}`):** tests whether the policy learned iterative rule chaining or only fixed-length templates (`generate_dataset`, [reasoning_tasks.py#L110-L125](../../src/rl_reasoning_lab/environments/reasoning_tasks.py#L110-L125)).
2. **Distractor edges (`num_distractors > 0`):** breaks positional shortcuts (e.g., `"always copy the first rule"`).
3. **Shortcut vs. counterbalanced split (`generate_shortcut_dataset`, [reasoning_tasks.py#L186-L263](../../src/rl_reasoning_lab/environments/reasoning_tasks.py#L186-L263)):** in the biased split, every training target is `'Z'`. In the counterbalanced split, no target is `'Z'`. A shortcut learner scores `100%` on biased data and `0%` on counterbalanced data.
4. **Counterfactual premise intervention (`create_counterfactual_intervention`, [reasoning_tasks.py#L128-L184](../../src/rl_reasoning_lab/environments/reasoning_tasks.py#L128-L184)):** mutates one edge (e.g., `B->C` becomes `B->X`) and updates the downstream chain. `TraceEvaluator.evaluate_counterfactual_pair` ([trace_evaluator.py#L137-L155](../../src/rl_reasoning_lab/verifiers/trace_evaluator.py#L137-L155)) returns `True` only if the model solved the original prompt *and* changed its answer to match the intervened target instead of repeating the old answer.

### Emitted traces vs. hidden computation

Remember the operational rule in [Tutorial 05](../05_rl_for_reasoning.md#1-what-reasoning-means-operationally-in-this-repository): **do not equate emitted `R:` tokens with internal neural reasoning.** A transformer computes forward passes token by token; it could pick `'D'` via a shortcut in the prompt and then emit `R: A->B; B->C; C->D` as post-hoc text. Counterfactual interventions and distractor tests probe whether the output *depends causally* on the intermediate premises.

### Rejection Sampling (Filtered SFT) vs. Online RL (`train_lm_ppo`)

Look at `rejection_sampling_step` ([reasoning_metrics.py#L168-L234](../../src/rl_reasoning_lab/evaluation/reasoning_metrics.py#L168-L234)):

1. Under `with torch.no_grad():`, sample `num_samples_per_prompt = 4` completions per prompt (`temperature = 0.8`).
2. Run `TraceEvaluator.evaluate(comp, ex)` and keep **only** trajectories where `report.answer_correct` is `True`.
3. Mask prompt tokens with `0.0` and completion tokens with `1.0`, then run one standard cross-entropy gradient step (`F.cross_entropy`) on those accepted trajectories.

Compare this side-by-side with `train_lm_ppo`:

| Dimension | Rejection Sampling (`rejection_sampling_step`) | Online RL (`train_lm_ppo`) | Best-of-$N$ (`evaluate_best_of_n`) |
| :--- | :--- | :--- | :--- |
| **Weights updated?** | **Yes** (standard cross-entropy) | **Yes** (clipped PPO + ref KL) | **No** (inference-time filtering only) |
| **Learns from failures?** | **No** (wrong rollouts are discarded) | **Yes** (negative advantages push down errors) | N/A |
| **Critic / clipping / ratio?** | **None** | Clipping + `old_log_probs` + `ref_model` | **None** |
| **Extra cost** | Multiple rollouts per prompt | Rollout buffer + multiple epochs | $N\times$ test-time tokens |

Notice one nuance in `rejection_sampling_step` ([reasoning_metrics.py#L197-L202](../../src/rl_reasoning_lab/evaluation/reasoning_metrics.py#L197-L202)): it filters on `report.answer_correct`, **not** `report.complete_path`. So if a model stumbles into the right answer via Candidate 2 (`B->X`), vanilla answer-filtered rejection sampling will also imitate that flawed trace!

**Checkpoint 2:** Why does `rejection_sampling_step` set `mask = [0.0] * len(prompt_ids) + [1.0] * len(gen_tokens)` and filter on `answer_correct`, and what risk does filtering only on `answer_correct` share with outcome-only PPO?

---

## 6. Evidence boundaries and safe CPU verification

Be careful not to confuse Phase 5 code/diagnostics with Phase 10's simulated numbers:
- [`tutorials/05_rl_for_reasoning.md`](../05_rl_for_reasoning.md) and [`experiments/phase5_rejection_sampling.py`](../../experiments/phase5_rejection_sampling.py) implement small-scale synthetic `GraphTraversalTask` demonstrations (`TinyTransformer`, `d_model=64`, `node_pool="ABCDEFGH"`).
- By contrast, the headline Phase 10 Process-vs-Outcome figures (`87.8%` vs `42.0%`, `66.5%` OOD depth, `CLAIM-10` and `CLAIM-11`) in the capstone report are **simulated treatment profiles**, not trained-policy measurements ([`docs/phase10_claims_audit.md`](../../docs/phase10_claims_audit.md)).

Run the unit and invariant tests for graph generation, trace parsing, length normalization, counterfactual pairs, Best-of-$N$, and rejection sampling on CPU:

```bash
pytest tests/test_reasoning.py -v
```

*(Next in reading path: [Rewards and Verifiers](06_rewards_and_verifiers_learning_guide.md).)*

---

## Checkpoint answers

- **Checkpoint 1:** `answer_correct` is `True` (`'D'` matches target), `step_validity` is `1.0` (`('M', 'N')` is a real distractor edge in `valid_edge_set`), `path_consistency` is `True` (a single step trivially has no broken join `k >= 1`), **but** `complete_path` is `False` because `steps[0][0] == 'M' != 'A'` and `steps[-1][1] == 'N' != 'D'`.
- **Checkpoint 2:** Zeroing the mask on `prompt_ids` prevents training cross-entropy loss on the given premise tokens; only the model's generated completion tokens are imitated. Filtering solely on `answer_correct` shares outcome-only RL's blind spot: any trajectory with hallucinated intermediate steps that still ends in the right answer enters the accepted training batch and gets reinforced.
