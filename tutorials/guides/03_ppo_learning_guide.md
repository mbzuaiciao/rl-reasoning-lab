# Learning PPO: reusing rollouts without breaking the policy

> **First-pass reading guide:** Read the main narrative in order to understand *why* reusing sampled rollouts creates a distribution mismatch, *how* the clipped ratio bounds updates across positive and negative advantages, and *where* gradients stop. Sections labeled **Optional implementation detail** unpack GAE and buffer internals and can be skipped on a first pass.

**Prerequisites:** Before starting here, review [Tutorial 01: RL from First Principles](../01_rl_first_principles.md) (states, actions, returns) and [Tutorial 02: Policy Gradients](../02_policy_gradients.md) (score-function gradient, baselines, and GAE). This companion builds toward [Tutorial 03: PPO](../03_ppo.md). Keep [ppo.py](../../src/rl_reasoning_lab/algorithms/ppo.py), [rollout.py](../../src/rl_reasoning_lab/trainers/rollout.py), and [test_ppo.py](../../tests/test_ppo.py) nearby.

---

## 1. Start with the problem

In `reinforce` ([policy_gradient.py#L36-L202](../../src/rl_reasoning_lab/algorithms/policy_gradient.py#L36-L202)), the agent plays an episode under its current policy $\pi_\theta$, computes one gradient update, and **throws the episode away**.

Why can we not simply loop over that same batch of transitions four or ten times?

Because the policy gradient identity assumes the data was sampled from the **current** policy $\pi_\theta$. The instant `optimizer.step()` changes the network weights from $\theta_{\text{old}}$ to $\theta$, the old rollout batch no longer reflects the probabilities of $\pi_\theta$. If you keep pushing up the log-probability of good actions from that stale batch without accounting for how much $\pi_\theta$ has already moved, the optimizer drives probabilities toward $1.0$ (or $0.0$) in huge steps and collapses the policy.

**Proximal Policy Optimization (PPO)** lets you reuse one collected batch for multiple optimization epochs while keeping the updated policy $\pi_\theta$ close to the behavior policy $\pi_{\theta_{\text{old}}}$ that collected the batch.

---

## 2. A numbered map before the equations

Look at `train_ppo` ([ppo.py#L121-L319](../../src/rl_reasoning_lab/algorithms/ppo.py#L121-L319)). Each outer iteration runs six steps:

1. **Collect a fixed rollout** of `rollout_steps` transitions (default `256`) using the current policy and critic under `torch.no_grad()`, saving each action's frozen `old_log_prob` and `value`.
2. **Compute advantages and value targets** once the rollout ends, using Generalized Advantage Estimation (`RolloutBuffer.finalize`, [rollout.py#L58-L88](../../src/rl_reasoning_lab/trainers/rollout.py#L58-L88)).
3. **Slice the buffer into shuffled minibatches** (`minibatch_size = 32`) across `epochs_per_rollout = 4` optimization passes.
4. **Re-evaluate the current policy** on each minibatch to get *fresh* `log_probs` and `entropy` with autograd enabled.
5. **Compute the clipped policy loss, entropy bonus, and critic MSE loss**, keeping updates cautious whenever the probability ratio leaves $[1 - \epsilon, 1 + \epsilon]$.
6. **Backpropagate separately** into the policy and value networks, clip gradient norms, and optionally stop early if approximate KL exceeds `1.5 * target_kl`.

Notice the split of labor: **data collection freezes what the old policy did; optimization only differentiates the new policy's log-probabilities against those frozen numbers.**

---

## 3. One concrete worked example to carry through

Take a single step in `CorridorEnv(length=5)` ([corridor.py#L11-L159](../../src/rl_reasoning_lab/environments/corridor.py#L11-L159)):

- The agent starts at state $s_0 = 0$ (encoded as one-hot `[1, 0, 0, 0, 0]`) and has two actions: `0 = LEFT`, `1 = RIGHT`.
- Suppose during rollout collection, the behavior policy assigned $\pi_{\theta_{\text{old}}}(\text{RIGHT} \mid s_0) = 0.20$. So `old_log_prob = ln(0.20) = -1.6094`.
- After one minibatch update, the updated policy assigns $\pi_\theta(\text{RIGHT} \mid s_0) = 0.30$. So `log_prob = ln(0.30) = -1.2040`.

How much did the action probability change? We compute the **probability ratio**:

$$
r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)} = \exp(\log \pi_\theta(a_t \mid s_t) - \log \pi_{\theta_{\text{old}}}(a_t \mid s_t)).
$$

For our example: $r_t(\theta) = \exp(-1.2040 - (-1.6094)) = 0.30 / 0.20 = 1.50$. The current policy now picks `RIGHT` $1.5\times$ as often as the behavior policy did.

### Surrogate objective vs. exact importance sampling

Why does PPO use $r_t(\theta)$ at each individual step?

- **Exact trajectory importance sampling** multiplies ratios across an *entire* trajectory: $\prod_{t=0}^{T-1} \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\theta_{\text{old}}}(a_t \mid s_t)}$ (the environment transition probabilities cancel out). Across long trajectories, multiplying many ratios causes massive variance.
- **PPO's local surrogate** replaces that trajectory product with the *per-step* ratio $r_t(\theta)$ multiplied by an advantage estimate $\hat{A}_t$: $L^{\mathrm{PG}}(\theta) = \hat{\mathbb{E}}_t[r_t(\theta)\hat{A}_t]$. At $\theta = \theta_{\text{old}}$, $r_t = 1$ and $\nabla_\theta L^{\mathrm{PG}}|_{\theta_{\text{old}}} = \hat{\mathbb{E}}_t[\nabla_\theta \log \pi_\theta(a_t \mid s_t)\hat{A}_t]$—identical to the standard policy gradient! Away from $\theta_{\text{old}}$, it is a *local first-order approximation* rather than an exact off-policy estimator.

### What happens in all four clipping cases

With $\epsilon = 0.2$, the allowed ratio interval is $[0.8, 1.2]$. PPO maximizes:

$$
L^{\mathrm{CLIP}}(\theta) = \hat{\mathbb{E}}_t \left[ \min\!\left( r_t(\theta)\hat{A}_t,\; \mathrm{clip}(r_t(\theta), 1-\epsilon, 1+\epsilon)\hat{A}_t \right) \right].
$$

Because PyTorch optimizers *minimize*, `compute_ppo_policy_loss` returns the negative of this expression. Look at the four numerical cases verified directly in `test_hand_computed_clipping_four_cases` ([test_ppo.py#L31-L72](../../tests/test_ppo.py#L31-L72)):

| Case | Advantage $\hat{A}_t$ | Ratio $r_t$ | Unclipped $r_t \hat{A}_t$ | Clipped $\mathrm{clip}(r_t, 0.8, 1.2)\hat{A}_t$ | `min` selected | Effect on gradient |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| 1. Good action pushed too far | `+2.0` | `1.5` | `+3.0` | `1.2 * 2.0 = +2.4` | **`+2.4` (clipped)** | Zero gradient; stops boosting `RIGHT` above `1.2x` |
| 2. Good action became rarer | `+2.0` | `0.6` | `+1.2` | `0.8 * 2.0 = +1.6` | **`+1.2` (unclipped)** | Full gradient pulls `RIGHT` back up |
| 3. Bad action became likelier | `-2.0` | `1.5` | `-3.0` | `1.2 * (-2.0) = -2.4` | **`-3.0` (unclipped)** | Full penalty pushes the bad action back down |
| 4. Bad action pushed too low | `-2.0` | `0.6` | `-1.2` | `0.8 * (-2.0) = -1.6` | **`-1.6` (clipped)** | Zero gradient; stops collapsing probability to `0` |

Why the `min` instead of symmetric clipping? Look at Case 3: if the policy mistakenly made a bad action ($A = -2.0$) *more* likely ($r = 1.5$), symmetric clipping would cap the loss at `-2.4` and *shield* the policy from the full `-3.0` penalty! Taking `min` creates a pessimistic lower bound so mistakes are never shielded.

**Checkpoint 1:** In our `CorridorEnv` example, `RIGHT` had $\pi_{\theta_{\text{old}}} = 0.20$ and $\pi_\theta = 0.30$ ($r = 1.50$). If the advantage of moving `RIGHT` is $\hat{A} = +2.0$ and $\epsilon = 0.2$, does `loss.backward()` push `RIGHT` higher on this minibatch? What if $\hat{A} = -2.0$?

---

## 4. Follow execution in code order

### Step A: Collecting and freezing the rollout (`train_ppo` + `RolloutBuffer`)

In `train_ppo` ([ppo.py#L190-L225](../../src/rl_reasoning_lab/algorithms/ppo.py#L190-L225)), the inner collection loop wraps policy and value calls in `with torch.no_grad():`:

- `action, log_prob = policy.sample_action_with_log_prob(state)` ([neural.py#L88-L95](../../src/rl_reasoning_lab/policies/neural.py#L88-L95)) turns integer `state` into a `[5]` one-hot vector, computes `[2]` logits, samples an integer action, and returns `log_prob`.
- `val = value_net.predict(state)` ([neural.py#L65-L70](../../src/rl_reasoning_lab/value_functions/neural.py#L65-L70)) predicts scalar $V_\phi(s_t)$.
- `buffer.add(...)` ([rollout.py#L35-L53](../../src/rl_reasoning_lab/trainers/rollout.py#L35-L53)) extracts plain Python `float(old_log_prob.item())` and `float(value.item())`.

Converting to Python `float`s guarantees **complete autograd detachment**: even if the policy updates later, `buffer.old_log_probs` never changes (verified by `test_frozen_old_log_probs_invariant`, [test_ppo.py#L112-L140](../../tests/test_ppo.py#L112-L140)).

Notice also line 203 of `ppo.py`: `done=step_outcome.terminated` rather than `terminated or truncated`. True termination ends future rewards, while truncation at `max_steps` still bootstraps from `last_val`.

### Step B: Bridging Policy Gradient and Critic/GAE (Optional implementation detail)

Once 256 steps are collected, `train_ppo` bootstraps `last_val = value_net.predict(state)` and calls `buffer.finalize(next_value=last_val, normalize_adv=True)` ([rollout.py#L58-L88](../../src/rl_reasoning_lab/trainers/rollout.py#L58-L88)).

Inside `compute_gae` ([advantage.py#L46-L99](../../src/rl_reasoning_lab/algorithms/advantage.py#L46-L99)), the loop walks **backward** from `t = T - 1` down to `0`. Expressed in C-style indexing:

```c
double last_gae = 0.0;
for (int t = T - 1; t >= 0; t--) {
    double non_terminal = 1.0 - d[t];
    double delta = r[t] + gamma * v_next[t] * non_terminal - v[t];
    advantages[t] = delta + gamma * lambda_ * non_terminal * last_gae;
    last_gae = advantages[t];
    targets[t] = advantages[t] + v[t];
}
```

- `delta` is the 1-step Temporal Difference residual: how much better did this single transition turn out than $V_\phi(s_t)$ expected?
- `lambda_` ($\lambda = 0.95$) blends 1-step TD (`lambda = 0`, low variance, critic-biased) with full Monte Carlo returns (`lambda = 1`, unbiased, high variance).
- `targets[t] = advantages[t] + v[t]` gives the regression target for training the critic $V_\phi(s_t)$.
- Finally, `normalize_advantages` ([advantage.py#L102-L117](../../src/rl_reasoning_lab/algorithms/advantage.py#L102-L117)) standardizes advantages across valid steps to zero mean and unit standard deviation.

### Step C: Minibatch shapes, C-style loss unpacking, and gradient boundaries

`buffer.get_minibatch_generator(batch_size=32, shuffle=True)` ([rollout.py#L90-L129](../../src/rl_reasoning_lab/trainers/rollout.py#L90-L129)) yields a dictionary of tensors for a `CorridorEnv(length=5)` minibatch (`B = 32`):

| Tensor key | Shape | Dtype | Role & Gradient status |
| :--- | :--- | :--- | :--- |
| `states` | `[32, 5]` | `float32` | One-hot state inputs (fixed data) |
| `actions` | `[32]` | `int64` | Integer actions taken during rollout (fixed) |
| `old_log_probs` | `[32]` | `float32` | Frozen $\log \pi_{\theta_{\text{old}}}(a_t \mid s_t)$ (no gradient) |
| `old_values` | `[32]` | `float32` | Frozen $V_{\phi_{\text{old}}}(s_t)$ (no gradient) |
| `returns` | `[32]` | `float32` | Frozen GAE targets $A_t + V_{\phi_{\text{old}}}(s_t)$ (no gradient) |
| `advantages` | `[32]` | `float32` | Frozen, normalized $\hat{A}_t$ (no gradient) |
| `masks` | `[32]` | `float32` | `1.0` for real steps, `0.0` for padding |

Inside the epoch loop ([ppo.py#L244-L289](../../src/rl_reasoning_lab/algorithms/ppo.py#L244-L289)):

1. `log_probs, entropy = policy.evaluate_actions(states_b, actions_b)` runs the forward pass of `CategoricalPolicy`, returning `[32]` and `[32]`. **This is where policy gradients enter.**
2. `compute_ppo_policy_loss` ([ppo.py#L31-L89](../../src/rl_reasoning_lab/algorithms/ppo.py#L31-L89)) computes the clipped surrogate and diagnostics. Unpacked into explicit C loops over `b = 0..B-1`:

```c
double loss_sum = 0.0, mask_sum = 0.0;
double kl_sum = 0.0, clip_count = 0.0;
for (int b = 0; b < B; b++) {
    double log_ratio = log_probs[b] - old_log_probs[b];
    double ratio = exp(log_ratio);

    double surr1 = ratio * advantages[b];
    double clipped = ratio;
    if (clipped < 1.0 - clip_eps) clipped = 1.0 - clip_eps;
    if (clipped > 1.0 + clip_eps) clipped = 1.0 + clip_eps;
    double surr2 = clipped * advantages[b];

    double step_loss = -(surr1 < surr2 ? surr1 : surr2);
    loss_sum += step_loss * masks[b];
    mask_sum += masks[b];

    // Diagnostics (no gradient)
    kl_sum += (old_log_probs[b] - log_probs[b]);
    if (fabs(ratio - 1.0) > clip_eps) clip_count += masks[b];
}
double denom = mask_sum > 1.0 ? mask_sum : 1.0;
double policy_loss = loss_sum / denom;
double approx_kl = kl_sum / B;
double clip_fraction = clip_count / denom;
```

3. `total_policy_loss = pol_loss - entropy_coef * entropy.mean()` updates **only** `policy.parameters()` via `policy_optimizer`.
4. Separately, `current_values = value_net(states_b)` (`[32]`) enters `compute_ppo_value_loss` ([ppo.py#L92-L118](../../src/rl_reasoning_lab/algorithms/ppo.py#L92-L118)) and updates **only** `value_net.parameters()` via `value_optimizer`.

Keeping `policy` and `value_net` as separate `nn.Module`s with detached `advantages` enforces a clean gradient boundary: critic loss never modifies the policy, and policy loss never modifies the critic.

**Checkpoint 2:** Look closely at the diagnostic line in `compute_ppo_policy_loss` (`ppo.py#L73`): `approx_kl = (old_log_probs - log_probs).mean().item()`. Why can this sampled estimator occasionally print a *negative* number on a finite minibatch, whereas Schulman's estimator `(ratio - 1) - log_ratio` noted in the comment is always $\ge 0$?

---

## 5. Diagnostics: Approximate KL and Clip Fraction

Watching two numbers during training tells you whether PPO's local trust region is holding:

- **`clip_fraction`**: fraction of active transitions where $|r_t - 1| > \epsilon$.
  - `0.00–0.05`: updates are very small; policy barely moves per epoch.
  - `0.10–0.25`: clipping actively caps outlier steps while most steps retain gradient.
  - `> 0.50`: most steps are hitting the clip wall; learning rate or `epochs_per_rollout` is too aggressive.
- **`approx_kl`**: tracks overall drift between $\pi_{\theta_{\text{old}}}$ and $\pi_\theta$. Even when individual ratios stay near $[0.8, 1.2]$, many small shifts together can move the overall distribution. Setting `target_kl` triggers early exit from the epoch loop when `diag["approx_kl"] > 1.5 * target_kl` ([ppo.py#L298-L300](../../src/rl_reasoning_lab/algorithms/ppo.py#L298-L300)).

### What existing scripts and tests show (and their boundaries)

- [`experiments/phase3_clipping_behavior.py`](../../experiments/phase3_clipping_behavior.py) compares unclipped surrogate vs. clipped PPO on the exact same frozen 128-step `CorridorEnv` rollout over multiple epochs: unclipped optimization drives probability ratios and KL rapidly outward, while `compute_ppo_policy_loss` holds ratios near the clip boundary.
- [`tutorials/03_ppo.md`](../03_ppo.md) notes `CLAIM-02` (clipped vs. unclipped KL); note that [`experiments/phase8_research_claim_audit.py`](../../experiments/phase8_research_claim_audit.py) computes `CLAIM-02` statistics from synthetic normal distributions calibrated to Phase 3 regimes, and clipping itself remains a **first-order heuristic**, not a strict second-order trust region like TRPO.

Run the existing CPU unit tests to verify every clipping case, frozen buffer invariant, padding mask, and `CorridorEnv` training run in under two seconds:

```bash
pytest tests/test_ppo.py -v
```

*(Next in reading path: [Language Models as Policies](04_language_models_as_policies_learning_guide.md).)*

---

## Checkpoint answers

- **Checkpoint 1:** When $\hat{A} = +2.0$ and $r = 1.50 > 1.2$, `min(3.0, 2.4)` picks the clipped term `1.2 * 2.0 = 2.4`, which treats $1.2$ as a constant—so its gradient with respect to $\theta$ is **zero**, stopping further boosting of `RIGHT` on this batch. When $\hat{A} = -2.0$ and $r = 1.50$, `min(-3.0, -2.4)` picks the unclipped `-3.0`, so `loss.backward()` applies the **full** gradient pushing `RIGHT` down.
- **Checkpoint 2:** Although $\mathbb{E}_{a \sim \pi_{\text{old}}}[\log \pi_{\text{old}}(a \mid s) - \log \pi_\theta(a \mid s)] = D_{\mathrm{KL}}(\pi_{\text{old}} \parallel \pi_\theta) \ge 0$ in expectation, individual samples can have $\log \pi_\theta(a_t \mid s_t) > \log \pi_{\theta_{\text{old}}}(a_t \mid s_t)$, making `old_log_probs - log_probs` negative on a finite minibatch. By contrast, $e^x - 1 - x \ge 0$ for all real $x$ (with $x = \log r_t$), so `(ratio - 1) - log_ratio` is non-negative term by term.
