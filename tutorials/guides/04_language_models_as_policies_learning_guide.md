# Learning Language Models as Policies: tokens, masks, and reference KL

> **First-pass reading guide:** Read the main narrative in order to see how autoregressive text generation maps directly onto an MDP, why prompt and padding masks are mandatory, and how three distinct policy roles interact inside `train_lm_ppo`. Sections marked **Optional implementation detail** unpack attention tensors and SFT batch shifting and can be skipped on a first pass.

**Prerequisites:** Builds on [Learning PPO](03_ppo_learning_guide.md) and accompanies [Tutorial 04: Language Models as Policies](../04_language_models_as_policies.md). Keep [tiny_transformer.py](../../src/rl_reasoning_lab/models/tiny_transformer.py), [lm_rollout.py](../../src/rl_reasoning_lab/trainers/lm_rollout.py), [lm_ppo.py](../../src/rl_reasoning_lab/algorithms/lm_ppo.py), and [test_language_models.py](../../tests/test_language_models.py) nearby.

---

## 1. Start with the problem

In PPO on `CorridorEnv`, states were integers `0..4` and actions were `LEFT` or `RIGHT`. A language model appears completely different: it reads a string like `"1 + 2 = "` and outputs `"3"`.

Where is the RL agent, and why not just train with supervised cross-entropy (SFT)?

1. **Teacher forcing hides mistakes (exposure bias):** During SFT (`train_sft`, [sft.py#L136-L189](../../src/rl_reasoning_lab/trainers/sft.py#L136-L189)), every token position sees the pristine ground-truth prefix. At test time, the model must feed its *own* sampled tokens back in. One bad token puts the model in a prefix it never practiced during SFT.
2. **Task verifiers are non-differentiable:** You cannot backpropagate through `int(clean) == expected_answer` in `ArithmeticTask.verify` ([language_tasks.py#L57-L80](../../src/rl_reasoning_lab/environments/language_tasks.py#L57-L80)). RL lets the model generate its own completions and learn from scalar verifier rewards.
3. **Unconstrained RL breaks language:** Optimizing only for `"3"` without anchoring to the base language distribution lets PPO drift into degenerate or ungrammatical token strings.

The key realization: **an autoregressive language model is already an RL policy**, where the state is the token prefix so far and the action is the next token ID.

---

## 2. A numbered map before the equations

Look at the complete SFT-then-PPO pipeline implemented across [sft.py](../../src/rl_reasoning_lab/trainers/sft.py), [lm_rollout.py](../../src/rl_reasoning_lab/trainers/lm_rollout.py), and [lm_ppo.py](../../src/rl_reasoning_lab/algorithms/lm_ppo.py):

1. **Warm-start with SFT** (`train_sft`): teach `TinyTransformer` valid formatting and arithmetic structure on demonstration pairs so RL does not start from random gibberish.
2. **Freeze a reference copy** `ref_model` ($\pi_{\text{ref}}$): clone the SFT weights as an immovable linguistic anchor.
3. **Generate rollouts** (`LMRolloutBuffer.collect_rollouts`): sample completions token by token under `torch.no_grad()`, recording each chosen token's frozen `old_log_prob`.
4. **Score each completion** (`LanguageRewardFunction`): run the deterministic verifier to assign one sequence reward ($+1.0$ correct, $0.0$ wrong, $-0.5$ malformed).
5. **Shift sequences and build action masks** (`get_minibatch_generator`): align `input_ids` with next-token `target_ids`, setting `action_masks = 0.0` on prompts and padding and `1.0` on generated action tokens.
6. **Run masked PPO + reference KL updates** (`train_lm_ppo`): update only `model` while comparing against frozen `old_log_probs` (trust region) and frozen `ref_model` (language anchor).

---

## 3. One concrete worked example: `"1 + 2 = "` -> `"3"`

Follow one example through `CharTokenizer` ([tokenizer.py#L8-L116](../../src/rl_reasoning_lab/models/tokenizer.py#L8-L116)), which has `vocab_size = 50` (`<PAD>=0`, `<BOS>=1`, `<EOS>=2`):

- **Prompt:** `"1 + 2 = "` encoded with `add_bos=True` gives 9 IDs:
  `prompt_ids = [1, 4, 17, 13, 17, 5, 17, 16, 17]` (`['<BOS>', '1', ' ', '+', ' ', '2', ' ', '=', ' ']`).
- **Generated completion:** suppose the policy samples token `6` (`'3'`) and then token `2` (`'<EOS>'`), so `generated_ids = [6, 2]`.
- **Full trajectory:** `full_ids = [1, 4, 17, 13, 17, 5, 17, 16, 17, 6, 2]` (length `11`).

Now map this onto the MDP table:

| Step $k$ | State / Prefix $s_k$ (`input_ids`) | Action $a_k$ (`target_ids`) | Policy $\pi_\theta(a_k \mid s_k)$ | Next state $s_{k+1}$ |
| :--- | :--- | :--- | :--- | :--- |
| Token 0 | `[1, 4, 17, 13, 17, 5, 17, 16, 17]` (len 9) | `6` (`'3'`) | `softmax(logits[0, 8, :])[6]` | Append `6` (deterministic!) |
| Token 1 | `[1, 4, 17, 13, 17, 5, 17, 16, 17, 6]` (len 10) | `2` (`'<EOS>'`) | `softmax(logits[0, 9, :])[2]` | Terminal state (`<EOS>`) |

Unlike a robot arm with noisy physics, **environment transition dynamics in text generation are deterministic concatenation** with probability $1.0$: appending action $a_k$ produces $s_{k+1}$. All randomness comes from sampling $a_k \sim \pi_\theta(\cdot \mid s_k)$.

### Why SFT warm-start matters here

`LanguageRewardFunction` ([language_rewards.py#L21-L62](../../src/rl_reasoning_lab/rewards/language_rewards.py#L21-L62)) scores `" 3"` as `+1.0`, `" 7"` as `0.0`, and non-digits like `"abc"` as `-0.5`. With random weights over 50 characters, `TinyTransformer` almost never emits valid digits followed by `<EOS>`, so rewards stay near `-0.5` and RL stalls. Warm-starting with `train_sft` puts the policy onto the valid digit manifold first (`experiments/phase4_sft_vs_rl.py`; note `CLAIM-03` in `docs/claims.md` covers this synthetic arithmetic regime, while `phase8_research_claim_audit.py` evaluates it via synthetic normal distributions).

**Checkpoint 1:** For `full_ids` of length `11` (`9` prompt tokens + `2` generated tokens), why does `input_ids = padded_ids[:, :-1]` have length `10`, and at which target indices does `action_masks` equal `1.0`?

---

## 4. Follow execution in code order

### Step A: Inside `TinyTransformer` and causal masking (Optional implementation detail)

Look at `TinyTransformer.forward` ([tiny_transformer.py#L139-L169](../../src/rl_reasoning_lab/models/tiny_transformer.py#L139-L169)) for batch size `B`, sequence length `T`, `d_model = 64`, `num_heads = 2`, `head_dim = 32`, `vocab_size = 50`:

1. `input_ids` (`[B, T]`) passes through `tok_embeddings(input_ids) + pos_embeddings(positions)` -> `[B, T, 64]`.
2. Each `TransformerBlock` ([tiny_transformer.py#L80-L103](../../src/rl_reasoning_lab/models/tiny_transformer.py#L80-L103)) applies LayerNorm, `CausalSelfAttention`, residual add, LayerNorm, and a 2-layer GELU FFN, keeping shape `[B, T, 64]`.
3. `head(ln_f(x))` projects `[B, T, 64]` -> `logits` of shape `[B, T, 50]`. Note line 137 ties output weights to input embeddings: `self.head.weight = self.tok_embeddings.weight`.

Inside `CausalSelfAttention.forward` ([tiny_transformer.py#L39-L77](../../src/rl_reasoning_lab/models/tiny_transformer.py#L39-L77)), `q`, `k`, `v` are reshaped to `[B, 2, T, 32]`, and attention scores `scores = (q @ k^T) / sqrt(32)` have shape `[B, 2, T, T]`. The causal mask zeroes out future access before softmax:

```c
// For batch b, head h, query position t, key position j:
for (int t = 0; t < T; t++) {
    for (int j = 0; j < T; j++) {
        if (j > t || (attention_mask != NULL && attention_mask[b][j] == 0.0)) {
            scores[b][h][t][j] = -INFINITY;
        }
    }
}
```

Because every future key `j > t` gets `-inf`, `softmax` assigns it probability `0.0`. Position `t` can read `0..t` and **never** peeks at token `t + 1` (verified in `test_causal_mask_invariant`, [test_language_models.py#L47-L66](../../tests/test_language_models.py#L47-L66)).

### Step B: Autoregressive rollout collection (`LMRolloutBuffer.collect_rollouts`)

In `collect_rollouts` ([lm_rollout.py#L37-L84](../../src/rl_reasoning_lab/trainers/lm_rollout.py#L37-L84)):

- Everything runs inside `with torch.no_grad():` with `model.eval()`.
- `model.generate` ([tiny_transformer.py#L189-L248](../../src/rl_reasoning_lab/models/tiny_transformer.py#L189-L248)) loops up to `max_new_tokens`, takes the last position's logits `[:, -1, :]` (`[1, 50]`), scales by `temperature`, samples one token from `Categorical(logits=scaled_logits)`, records `log_p`, and concatenates `next_token` onto `current_ids` until `<EOS>` or the limit.
- Notice one subtlety in `generate` (lines 234–236): `next_token` is sampled from `logits / temperature`, while `log_p = dist.log_prob(next_token)` is computed on that same `Categorical(logits=scaled_logits)`.
- `reward_fn(prompt_str, comp_str)` scores the decoded completion, storing scalar `reward` and frozen `old_log_probs` in `LMSequenceSample`.

### Step C: Causal shifting, padding, and action masking (`get_minibatch_generator`)

`LMRolloutBuffer.get_minibatch_generator` ([lm_rollout.py#L86-L153](../../src/rl_reasoning_lab/trainers/lm_rollout.py#L86-L153)) packs `n` variable-length trajectories up to `max_seq_len` into aligned arrays:

- `padded_ids`: `[n, max_seq_len]` filled with `pad_token_id = 0`.
- Shift by 1 for next-token prediction:
  - `input_ids = padded_ids[:, :-1]` (`[n, max_seq_len - 1]`)
  - `target_ids = padded_ids[:, 1:]` (`[n, max_seq_len - 1]`)
- Why `start_target_idx = prompt_len - 1` ([lm_rollout.py#L114-L120](../../src/rl_reasoning_lab/trainers/lm_rollout.py#L114-L120))?
  In our `"1 + 2 = "` example (`prompt_len = 9`, `gen_len = 2`, `max_seq_len = 11`), `input_ids[8]` is the final prompt token `' '` (`17`), and `target_ids[8]` is the *first generated token* `'3'` (`6`). Expressed as a C loop for trajectory `i`:

```c
int start_target_idx = prompt_len - 1;  // 9 - 1 = 8
for (int k = 0; k < gen_len; k++) {
    int tgt_idx = start_target_idx + k; // 8, 9
    if (tgt_idx < max_seq_len - 1) {
        action_masks[i][tgt_idx] = 1.0;
        old_log_probs[i][tgt_idx] = sample_old_log_probs[k];
    }
}
```

Thus indices `0..7` (predicting the prompt tokens) have `action_masks = 0.0`, padding indices after `EOS` (if another sequence in the batch is longer) have `action_masks = 0.0`, and **only generated action tokens (`8, 9`) have `action_masks = 1.0`**.

- Sequence rewards are standardized across the rollout batch: `norm_rewards = (rewards - mean) / (std + 1e-8)`, then broadcast to every action token in that sequence: `advantages[i][t] = norm_rewards[i] * action_masks[i][t]`.

### Step D: Three policies inside `train_lm_ppo` and where gradients flow

Read the inner loop of `train_lm_ppo` ([lm_ppo.py#L75-L129](../../src/rl_reasoning_lab/algorithms/lm_ppo.py#L75-L129)):

```python
logits = model(inputs)              # [B, T, V], trainable (gradients ON)
dist = Categorical(logits=logits)
log_probs = dist.log_prob(targets)  # [B, T], gradients ON
entropy = dist.entropy()            # [B, T], gradients ON
```

Here `T = max_seq_len - 1` and `V = 50`. Keep the **three policy roles** crystal clear:

| Role in `train_lm_ppo` | Variable / Model | Trainable? | Purpose in loss |
| :--- | :--- | :--- | :--- |
| **Current policy** $\pi_\theta$ | `model` -> `log_probs` | **Yes** (Adam updates `model.parameters()`) | Evaluated at each epoch to compute `ratio` and gradients |
| **Behavior (old) policy** $\pi_{\theta_{\text{old}}}$ | `old_log_probs` tensor | **No** (frozen floats from rollout) | Denominator of PPO ratio `exp(log_probs - old_log_probs)` |
| **Reference policy** $\pi_{\text{ref}}$ | `ref_model` -> `ref_log_probs` | **No** (called inside `torch.no_grad()`) | Linguistic anchor from SFT; prevents degenerate drift |

Look at how `train_lm_ppo` applies the reference KL penalty ([lm_ppo.py#L100-L116](../../src/rl_reasoning_lab/algorithms/lm_ppo.py#L100-L116)):

```python
with torch.no_grad():
    ref_logits = ref_model(inputs)
    ref_dist = Categorical(logits=ref_logits)
    ref_log_probs = ref_dist.log_prob(targets)

token_ref_kl = (log_probs - ref_log_probs) * masks
ref_kl_loss = ref_kl_coef * (token_ref_kl.sum() / mask_sum)
```

Then `total_loss = policy_loss + ref_kl_loss + entropy_loss` runs `total_loss.backward()` and updates **only** `model.parameters()`. Notice an important implementation detail: `lm_ppo.py` adds `ref_kl_coef * mean(log_probs - ref_log_probs)` directly into `total_loss` (acting on the sampled action token's log-probability ratio) rather than subtracting it inside the reward array before GAE; both penalize drifting away from $\pi_{\text{ref}}$ while keeping `ref_model` completely frozen (`test_lm_ppo_step_and_frozen_ref`, [test_language_models.py#L169-L193](../../tests/test_language_models.py#L169-L193)).

Unpacking the masked loss reduction into C loops over batch `b = 0..B-1` and time `t = 0..T-1`:

```c
double pol_sum = 0.0, kl_sum = 0.0, ent_sum = 0.0, mask_sum = 0.0;
for (int b = 0; b < B; b++) {
    for (int t = 0; t < T; t++) {
        double m = masks[b][t];
        if (m == 0.0) continue; // skip prompt and padding
        double ratio = exp(log_probs[b][t] - old_log_probs[b][t]);
        double s1 = ratio * advantages[b][t];
        double cr = ratio < 1.0 - clip_eps ? 1.0 - clip_eps : (ratio > 1.0 + clip_eps ? 1.0 + clip_eps : ratio);
        double s2 = cr * advantages[b][t];
        pol_sum += -(s1 < s2 ? s1 : s2);
        kl_sum  += (log_probs[b][t] - ref_log_probs[b][t]);
        ent_sum += entropy[b][t];
        mask_sum += 1.0;
    }
}
double denom = mask_sum > 1.0 ? mask_sum : 1.0;
double total_loss = (pol_sum / denom) + ref_kl_coef * (kl_sum / denom) - entropy_coef * (ent_sum / denom);
```

**Checkpoint 2:** What breaks in `train_lm_ppo` if you forget `action_masks` (so prompt tokens and `<PAD>` tokens get `mask = 1.0`)? And what happens if `ref_model` were accidentally updated with the same optimizer as `model`?

---

## 5. Observed mechanics and safe verification

Two small local scripts illustrate the design tradeoffs:

- [`experiments/phase4_sft_vs_rl.py`](../../experiments/phase4_sft_vs_rl.py) chains `train_sft` -> `train_lm_reinforce` / `train_lm_ppo` on `ArithmeticTask` (`80` train, `40` test examples).
- [`experiments/phase4_reference_kl.py`](../../experiments/phase4_reference_kl.py) sweeps `ref_kl_coef` across `{0.0, 0.05, 0.2, 1.0}`: at `0.0`, the policy is free to drift arbitrarily far from SFT syntax; at `1.0`, strong KL anchoring resists moving away from `ref_model`.

Verify all tokenizer, causal-mask, SFT-masking, rollout-buffer, and frozen-reference tests on CPU:

```bash
pytest tests/test_language_models.py -v
```

*(Next in reading path: [RL for Multi-Step Reasoning](05_rl_for_reasoning_learning_guide.md).)*

---

## Checkpoint answers

- **Checkpoint 1:** `input_ids` drops the final token (`padded_ids[:, :-1]`) because every input position `t` predicts `target_ids[:, t] = padded_ids[:, t + 1]`, leaving `11 - 1 = 10` prediction positions (`0..9`). Since `prompt_len = 9`, the first generated token `'3'` sits at `target_ids[8]` (`start_target_idx = 9 - 1 = 8`) and `<EOS>` sits at `target_ids[9]`, so `action_masks` is `1.0` at indices `8` and `9` and `0.0` at `0..7`.
- **Checkpoint 2:** Without `action_masks`, prompt tokens (`"1 + 2 = "`) receive policy gradients weighted by answer reward—treating user input as model actions—and padding tokens dilute the mean by inflating `mask_sum`. If `ref_model` shared weights or updates with `model`, `log_probs - ref_log_probs` would stay near zero and the KL anchor would vanish.
