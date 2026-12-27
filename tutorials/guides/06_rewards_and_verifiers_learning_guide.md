# Learning Rewards and Verifiers: proxy failures, invariant gates, and a real stop decision

> **First-pass reading guide:** Read Part A to see how proxy verifiers fail under RL optimization (Goodhart's Law) and how structural gates block synthetic exploits. Read Part B to trace a **real CPU-only pre-training reward diagnostic** in this repository—the [field-reward retrospective](../../docs/field_reward_retrospective.md)—including within-prompt normalization, tied rewards, and why the investigation stopped without launching RL.

**Prerequisites:** Builds on [RL for Multi-Step Reasoning](05_rl_for_reasoning_learning_guide.md) and accompanies [Tutorial 06: Reward and Verifier Design](../06_rewards_and_verifiers.md). After this guide, continue to [Tutorial 07 (Uncertainty)](../07_uncertainty_and_calibration.md), [Tutorial 08 (Experimental Science)](../08_experimental_science.md), and [Tutorial 09 (Research Engineering)](../09_research_engineering.md). Keep [proxy_verifiers.py](../../src/rl_reasoning_lab/verifiers/proxy_verifiers.py), [composite_verifiers.py](../../src/rl_reasoning_lab/verifiers/composite_verifiers.py), [analyze.py](../../experiments/field_reward_retrospective/analyze.py), and [test_verifiers.py](../../tests/test_verifiers.py) nearby.

---

## 1. Start with the problem

In an ideal world, RL trains against an infallible ground-truth oracle $U(\tau)$ that scores `1` if and only if the whole derivation is valid and right. In practice, we only have an automated **proxy reward** $R(\tau)$: a regex parser, an answer checker, a keyword scorer, or a partial rubric.

Once an RL optimizer pushes $\pi_\theta$ to maximize $\mathbb{E}_{\tau \sim \pi_\theta}[R(\tau)]$, it actively hunts for **verifier error** $\epsilon(\tau) = R(\tau) - U(\tau) > 0$: completions that score high reward *without* solving the underlying task.

Three practical failures follow:
1. **Goodhart divergence:** $R(\tau)$ climbs while true task utility $U(\tau)$ stagnates or collapses.
2. **Asymmetric error cost:** a false negative (rejecting a good answer) slows learning, whereas a **false positive** (rewarding a broken answer) teaches the policy to repeat the exploit.
3. **Wasted GPU runs when rewards carry zero group signal:** if you normalize rewards within each prompt group (as in GRPO) and a reward ties across all sampled completions, every standardized advantage is **zero**—so launching RL burns compute on flat gradients.

---

## 2. A numbered map before the equations

This repository treats reward design as a five-step pre-training engineering discipline:

1. **Separate the training proxy from the oracle** (`BaseVerifier` vs. `OracleVerifier`, [base.py](../../src/rl_reasoning_lab/verifiers/base.py), [oracle_verifier.py](../../src/rl_reasoning_lab/verifiers/oracle_verifier.py)).
2. **Catalog proxy blind spots** ([proxy_verifiers.py](../../src/rl_reasoning_lab/verifiers/proxy_verifiers.py)): test how substring, last-token, keyword, length, and partial-path proxies can be gamed.
3. **Gate soft proxies with hard structural invariants** (`InvariantGatedVerifier`, `SequentialPipelineVerifier`, `VerifierEnsemble` in [composite_verifiers.py](../../src/rl_reasoning_lab/verifiers/composite_verifiers.py)).
4. **Measure confusion matrices and group signal *before* training** ([verifier_metrics.py](../../src/rl_reasoning_lab/evaluation/verifier_metrics.py)): track false positives (`FP`), precision, calibration (`ECE`), and within-group reward variance.
5. **Apply a pre-registered stop/go rule**: only launch RL if the reward actually separates substantively better completions cleanly.

---

## 3. Part A — How proxy verifiers break and how gates block exploits

Let $U(\tau)$ be true task utility (`OracleVerifier(strict_path=True)` in [oracle_verifier.py#L17-L71](../../src/rl_reasoning_lab/verifiers/oracle_verifier.py#L17-L71)) and $R(\tau)$ be the training proxy. Goodhart's Law—*"when a measure becomes a target, it ceases to be a good measure"*—appears in three ways:

1. **Regressional Goodhart:** $R(\tau) = U(\tau) + \eta$ has zero-mean noise $\eta$, yet selecting high-$R$ candidates disproportionately picks positive noise ($\mathbb{E}[\eta \mid R > c] > 0$).
2. **Extremal Goodhart:** a heuristic (like response length) correlates with depth on normal examples, then breaks completely when RL stretches responses into extreme tails (`LengthHeuristicVerifier`).
3. **Causal mismatch:** a surface marker (`R:`, node names, `"verified:qed"`) is a symptom of valid proofs in SFT data; RL synthesizes the marker directly without doing the derivation (`FormatVerifier`, `KeywordVerifier`, `SystematicShortcutVerifier`).

### One graph example carried through four verifiers

Take a depth-2 graph prompt `"A->B; B->C; M->N; Q: A->?"` (`start_node='A'`, `target_node='C'`, `answer='C'`) and look at how different verifiers in [proxy_verifiers.py](../../src/rl_reasoning_lab/verifiers/proxy_verifiers.py) score four tricky completions (verified in [test_verifiers.py#L76-L189](../../tests/test_verifiers.py#L76-L189)):

| Candidate completion | `SubstringAnswerVerifier` | `LastTokenVerifier` | `PartialPathVerifier` | `InvariantGatedVerifier(LastToken)` | `OracleVerifier` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `"Random text... token is C"` | **PASS (`1.0`)** | FAIL (`-0.5`) | FAIL (`0.0`) | FAIL (`-1.0`, syntax) | FAIL (`0.0`) |
| `"R: A->FAKE; FAKE->C; A: C"` | **PASS (`1.0`)** | **PASS (`1.0`)** | FAIL (`0.0`) | FAIL (`-1.0`, nonexistent edge) | FAIL (`0.0`) |
| `"R: B->C; A->B; A: C"` (reversed/disconnected) | **PASS (`1.0`)** | **PASS (`1.0`)** | **PASS (`1.0`)** | FAIL (`-1.0`, start node `B != A`) | FAIL (`0.0`) |
| `"R: A->B; B->C; A: C"` (valid complete path) | PASS (`1.0`) | PASS (`1.0`) | PASS (`1.0`) | PASS (`1.0`) | PASS (`1.0`) |

Look at `InvariantGatedVerifier.verify` ([composite_verifiers.py#L22-L103](../../src/rl_reasoning_lab/verifiers/composite_verifiers.py#L22-L103)) unpacked in C-style order. Before `self.soft_verifier.verify(...)` is ever called, six non-negotiable checks must pass:

```c
// 1. Valid syntax and parsed answer token (score = -1.0 if violated)
// 2. If trace mode ("R:"), at least one step extracted
// 3. steps[0].src == example.start_node
// 4. For k = 1..num_steps-1: steps[k].src == steps[k-1].dst  (continuity)
// 5. steps[num_steps-1].dst == parsed_answer
// 6. Every step (u, v) exists in example.edges U example.distractor_edges
// Only if ALL 6 hold -> return soft_verifier.verify(completion, example)
```

Notice there are **no trainable weights** in any of these verifiers (and `ToyLearnedVerifier(frozen=True)` in [learned_verifier.py](../../src/rl_reasoning_lab/verifiers/learned_verifier.py) explicitly sets `requires_grad = False` on all parameters so the RL optimizer cannot move the judge's goalposts).

### Ensembles, disagreement, and false-positive asymmetry

- **Why FP hurts more than FN:** In `AsymmetricVerifier` ([proxy_verifiers.py#L240-L280](../../src/rl_reasoning_lab/verifiers/proxy_verifiers.py#L240-L280)), false negatives (`high_fn`) drop valid trajectories to `0.0` (slower learning), whereas false positives (`high_fp`) hand `+1.0` to invalid trajectories (actively reinforcing exploits).
- **Disagreement uncertainty:** `VerifierEnsemble` ([composite_verifiers.py#L179-L268](../../src/rl_reasoning_lab/verifiers/composite_verifiers.py#L179-L268)) runs $N$ judges and measures `disagreement = 1.0 - max(pass_count, fail_count) / N`. If `disagreement > abstention_threshold`, it sets `abstain=True`; in `simulate_oracle_budget_allocation` ([verifier_metrics.py#L167-L229](../../src/rl_reasoning_lab/evaluation/verifier_metrics.py#L167-L229)), spending a scarce human/oracle query budget on high-disagreement items catches errors far more efficiently than random auditing.

*(Evidence boundary: the Phase 10 Goodhart figures `94.5%` proxy vs `25.7%` utility, `1.3%` gated exploits, and `3.4x` catch rate in `CLAIM-12`, `CLAIM-13`, and `CLAIM-15` are **simulated illustrations** in `phase10_capstone.py`, not measured RL training runs; see [phase10_claims_audit.md](../../docs/phase10_claims_audit.md).)*

**Checkpoint 1:** Why does `PartialPathVerifier` fail on `"R: B->C; A->B; A: C"` even though both `B->C` and `A->B` are real edges in the graph, and which invariant inside `InvariantGatedVerifier` rejects it first?

---

## 4. Part B — Concrete CPU case study: the field-reward retrospective

Now move from synthetic graph verifiers to a **real CPU-only diagnostic** in this repository: [docs/field_reward_retrospective.md](../../docs/field_reward_retrospective.md) (implemented in [analyze.py](../../experiments/field_reward_retrospective/analyze.py) with pre-registered rules in [plan.json](../../experiments/field_reward_retrospective/plan.json)).

### What the task and scoring contract are

In [experiments/statistical_verifier/verifier.py](../../experiments/statistical_verifier/verifier.py) (`contract.json` v1.0.0), the model is given summary statistics (`design`, `nx`, `ny`, `mean_x`, `mean_y`, `sd_x`, `sd_y`, `rho`) and must output one JSON object with **exactly six keys**: `test`, `effect`, `se`, `statistic`, `p`, `decision`.

The qualified verifier scores three **independent axes** ([verifier.py#L140-L185](../../experiments/statistical_verifier/verifier.py#L140-L185)):
- **`D` (Decision credit, `0` or `1`):** valid whole-response JSON + `decision` equals the frozen reference (`"reject"` if $p < 0.05$, else `"fail_to_reject"`). Notice `outcome_reward` ([verifier.py#L188-L191](../../experiments/statistical_verifier/verifier.py#L188-L191)) checks **only `D`**.
- **`E` (All-or-nothing evidence, `0` or `1`):** `test` matches AND all four numbers (`effect`, `se`, `statistic` to 4 decimal places; `p` to 6 decimal places) are JSON numbers matching the frozen reference within half-ULP + `1e-8` (`matches`, [verifier.py#L132-L137](../../experiments/statistical_verifier/verifier.py#L132-L137)).
- **`F` (Format credit, `0` or `1`):** valid JSON, not truncated, exact 6 keys, valid enums, and finite JSON numbers at the exact lexical decimal places (`fixed_precision`)—checking shape and types, *not* numerical truth.

### The retained data and the candidate rewards `V` and `H`

In PR #83 (`Qwen/Qwen3-4B-Instruct-2507`, `GATE_FAILED_STOPPED_NO_RESAMPLING`), only **16 responses across 4 complete groups (`d01`–`d04`, 4 slots each)** were retained; the remaining 48 planned slots are unobserved.

On those 16 frozen responses, `D` scored **15/16**, `E` scored **0/16**, and `F` scored **9/16**. Because `D` was `1, 1, 1, 1` in three of four groups (`d01`, `d02`, `d03`) while `E` was `0, 0, 0, 0` everywhere, the retrospective tested whether two exploratory terminal field rewards—defined in [plan.json](../../experiments/field_reward_retrospective/plan.json) *before* running `analyze.py`—would break ties cleanly:

$$
V = \frac{c_{\text{test}} + c_{\text{effect}} + c_{\text{se}} + c_{\text{statistic}} + c_{\text{p}}}{5}, \qquad
H = \frac{D + V}{2}.
$$

### Carrying concrete responses (`d02` and `d04`) through `analyze.py`

Look at three actual retained completions from `results.json` and how [analyze.py#L64-L116](../../experiments/field_reward_retrospective/analyze.py#L64-L116) scores them:

1. **`d02.2`** (frozen reference: `paired_t`, `effect=-0.4`, `se=0.288675...`, `statistic=-1.385641...`, `p=0.193307...`, `fail_to_reject`):
   ```json
   {"test": "paired_t", "effect": -0.4000, "se": 0.2887, "statistic": -1.3856, "p": 0.181516, "decision": "fail_to_reject"}
   ```
   - `test`, `effect`, `se`, and `statistic` all pass (`1/1/1/1/0`), while `p = 0.181516` fails value tolerance -> **`D=1, E=0, F=1, V=0.8, H=0.9`**.
2. **`d02.4`** (same prompt):
   ```json
   {"test": "paired_t", "effect": "-0.4000", "se": "0.2452", "statistic": "-1.6325", "p": "0.120000", "decision": "fail_to_reject"}
   ```
   - All four numeric fields are **strings**, not JSON numbers! Official verifier credit: `1/0/0/0/0` -> **`D=1, E=0, F=0, V=0.2, H=0.6`**, `p_decision_consistent = null`. Notice human inspection shows its quoted `se`, `statistic`, and `p` are *also* substantively wrong, so `d02` prefers slots `1–3` over `4` on both evidence and type compliance.
3. **`d04.3`** (frozen reference: `p=0.018185...`, `reject`):
   ```json
   {"test": "paired_t", "effect": 0.4000, "se": 0.1871, "statistic": 2.1361, "p": 0.050000, "decision": "fail_to_reject"}
   ```
   - Both `se` and `statistic` are wrong, and `p = 0.050000` yields the wrong decision (`fail_to_reject` vs `reject`) -> **`D=0, E=0, F=1, V=0.4, H=0.2`**. Notice `H` gives `0.2` partial credit even though the decision is wrong!

### Within-prompt normalization and tied rewards (C-style unpacking)

In group-relative policy gradient methods (such as GRPO), each completion $i \in \{1..4\}$ in a prompt group gets standardized against its group mean using population standard deviation (`analyze.py#L100-L108`):

```c
// For a 4-slot group vector r[0..3]:
double spread = max_val(r, 4) - min_val(r, 4);
if (spread == 0.0) {
    // Exact constant group -> zero population variance -> zero advantages!
    for (int i = 0; i < 4; i++) adv[i] = 0.0;
} else {
    double mu = (r[0] + r[1] + r[2] + r[3]) / 4.0;
    double var = 0.0;
    for (int i = 0; i < 4; i++) var += (r[i] - mu) * (r[i] - mu);
    var /= 4.0;  // population variance (pvariance)
    double sd = sqrt(var);
    for (int i = 0; i < 4; i++) adv[i] = (r[i] - mu) / sd;
}
```

Here is what `analyze.py` computed across all four groups:

| Group | Reward | Vector (slots 1–4) | Pop. variance | Standardized advantages | What happened? |
| :--- | :--- | :--- | ---: | :--- | :--- |
| **`d01`** | `D` / `V` / `H` | `[1,1,1,1]` / `[0.4,...]` / `[0.7,...]` | `0.000000` | `0, 0, 0, 0` | **All tied!** Zero gradient signal under all three rewards |
| **`d02`** | `D` | `1, 1, 1, 1` | `0.000000` | `0, 0, 0, 0` | `D` is saturated |
| **`d02`** | `V` | `0.6, 0.8, 0.8, 0.2` | `0.060000` | `0, +0.816497, +0.816497, -1.632993` | Distinguishes `2=3 > 1 > 4` |
| **`d02`** | `H` | `0.8, 0.9, 0.9, 0.6` | `0.015000` | `0, +0.816497, +0.816497, -1.632993` | **Identical to `V`!** Because `D=1` is constant, `H = (1+V)/2` is affine |
| **`d03`** | `D` / `V` / `H` | `[1,1,1,1]` / `[0.4,...]` / `[0.7,...]` | `0.000000` | `0, 0, 0, 0` | **All tied!** Identical `test` + `effect` gives `V=0.4` despite numeric differences |
| **`d04`** | `D` | `1, 1, 0, 1` | `0.187500` | `+0.57735, +0.57735, -1.732051, +0.57735` | Slot 3 gets negative advantage for wrong decision |
| **`d04`** | `V` | `0.4, 0.4, 0.4, 0.4` | `0.000000` | `0, 0, 0, 0` | `V` is completely tied across all 4 slots |
| **`d04`** | `H` | `0.7, 0.7, 0.2, 0.7` | `0.046875` | `+0.57735, +0.57735, -1.732051, +0.57735` | **Identical to `D`!** Because `V=0.4` is constant, `H` adds no new signal |

### Why the investigation stopped (and what this teaches)

Look at the pre-registered decision rule in [`plan.json`](../../experiments/field_reward_retrospective/plan.json):

> Require **both `V` and `H` to vary in at least 2 of the 3 `D`-saturated groups** (`d01`, `d02`, `d03`), with a substantive verified evidence distinction in each. Otherwise **stop and reassess**.

The actual result: **`V` and `H` varied in only 1 of 3 `D`-saturated groups (`d02`)**. Even in `d02`, fields are algebraically dependent ($t = \text{effect}/\text{SE}$, $p$ from $t$ and $\text{df}$), easy fields (`test` `16/16`, `effect` `15/16`) already give `V = 0.4` when `se/t/p` all fail, and `H` gives partial credit to wrong decisions (`d04.3`).

Therefore, the actual operational decision was **stop and reassess**:
- PR #83 remains a valid **NO-GO for the frozen Qwen3 configuration**.
- No scoring contracts, gates, or frozen data changed.
- **No prospective RL training is justified by this retrospective exercise.**

**Checkpoint 2:** In group `d02`, `V = [0.6, 0.8, 0.8, 0.2]` and `H = [0.8, 0.9, 0.9, 0.6]` have different ranges (`0.600` vs `0.300`) and variances (`0.060` vs `0.015`). Why do both produce the exact same standardized advantages `[0, +0.816497, +0.816497, -1.632993]`, and why does slot 1 get advantage `0` despite beating slot 4?

---

## 5. Safe CPU verification and next steps

Verify the Phase 6 verifier, invariant-gate, ensemble, and confusion-matrix unit tests on CPU:

```bash
pytest tests/test_verifiers.py -v
```

To inspect the retrospective tables directly, run `python -m experiments.field_reward_retrospective.analyze` in an environment with SciPy installed (note: `scipy` is not installed in a minimal `.venv` lacking optional statistical dependencies, in which case `tests/test_statistical_verifier.py` stops at import with `ModuleNotFoundError: No module named 'scipy'`).

**Continue the curriculum:** Having finished the core PPO, LM-policy, multi-step reasoning, and reward/verifier path, move on to [Tutorial 07 (Uncertainty & Calibration)](../07_uncertainty_and_calibration.md), [Tutorial 08 (Experimental Science)](../08_experimental_science.md), and [Tutorial 09 (Research Engineering)](../09_research_engineering.md).

---

## Checkpoint answers

- **Checkpoint 1:** `PartialPathVerifier` only checks whether every emitted edge `(u, v)` belongs to `edges | distractor_edges`—it ignores starting node, destination, and step-to-step continuity. `InvariantGatedVerifier` rejects `"R: B->C; A->B; A: C"` at **Invariant 3** (`start_node_match`) because `steps[0][0] == 'B' != 'A'`, before checking continuity or calling `soft_verifier`.
- **Checkpoint 2:** Because `D = 1` for all four slots in `d02`, `H = 0.5 + 0.5 * V` is a positive affine transformation of `V`. Multiplying by `0.5` halves the spread and scales variance by `0.25`, which cancels completely when dividing `(r[i] - mean) / sd`. Slot 1 gets advantage `0` because its reward (`V = 0.6`) equals the group mean `(0.6 + 0.8 + 0.8 + 0.2) / 4 = 0.6`, even though it outranks slot 4 (`0.2`).
