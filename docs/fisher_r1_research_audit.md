# Fisher-R1 statistical generalization: research audit

Date: 2026-11-29. Status: **research audit complete; pilot proposed, not executed**.

The available evidence supports improved performance on P-Bench after statistical post-training. It does **not yet distinguish broad statistical reasoning transfer from specialization to shared methods, analytical workflows, and scoring targets**. These explanations can coexist. The useful next question is how much of the advantage survives controlled changes to the inferential problem, with workflow completion measured separately.

This is an additive investigation. It does not modify the repository’s experiments, claim registry, conclusions, or EXP-020C execution status. No GPU jobs, model inference, training, model-weight downloads, task generation, or infrastructure development were performed. Only paper text, small source files, public metadata, and the 149 KB benchmark index were retrieved. See the [proposed pilot](fisher_r1_pilot_protocol.md) and [source manifest](fisher_r1_sources.json).

## Instructions and review boundary

No `AGENTS.md` exists in the starting checkout (`09521c364a6846c2829870996503f9f4907d1e32`), its applicable parent directories, or the recursively inspected current remote `main` tree (`3086097c6a7e75fa488a57d0723cb5618c699478`). Hidden-file and tracked-file searches also found none. Consequently there was no repository `AGENTS.md` to read or apply; none was invented. The research PR is based on remote `main` in an isolated worktree, excluding the separate, unmerged EXP-020C fix while leaving the original checkout intact.

Reviewed: [arXiv v1](https://arxiv.org/html/2608.07437v1) (August 7), [v2](https://arxiv.org/html/2608.07437v2) (November 25), including appendices A–D, the released GitHub tree and relevant training/evaluation sources, and Hugging Face cards, configuration, file inventories and benchmark split metadata. The appendix supplies generation descriptions, an example task, and a Welch template figure; it is not a downloadable generator package. No separate supplementary archive was linked in the inspected release tree.

The public discussion requires special care: OpenReview’s [forum](https://openreview.net/forum?id=ShMNgympCf) and API were inaccessible (browser verification / HTTP 403). A [discussion mirror](https://acceptodds.com/papers/neurips2026-152494) exposes author-attributed responses. Its claims are leads, **not primary-source-verified evidence**. They materially constrain novelty, but cannot be treated as independently reproduced results. Obtain the original responses and supplementary tasks before making publication-level absence claims.

## What is trained and measured

The paper describes 8,642 synthetic tasks across 27 methods. Generation crosses method, 5–7 domain scenarios per method, four sample-size levels, null/borderline/medium effects, hint/non-hint prompts, and three seeds; it adds 60 missingness/outlier variants. The actual retained grid, per-method counts, and train/validation assignments cannot be reconstructed from the prose. A complete Cartesian product at the stated minimum would exceed 8,642 tasks; filtering or subsampling details are needed. Training sizes span roughly 30 to 4,800 observations. Answer keys come from the reference analysis on each realized sample, rather than the generating effect label. [Paper §§4.1–4.2, C.2–C.3](https://arxiv.org/html/2608.07437v2#S4).

Claude-Sonnet-4.6 produced 4,611 teacher trajectories, of which 3,851 passed filtering for supervised fine-tuning (SFT). Fisher then uses DAPO with multi-turn R execution, eight rollouts per group, and outcome rewards. The paper weights transformed p-value proximity by 0.9 and conclusion correctness by 0.1, gated by output format. It does not directly supervise the validity of every intermediate inferential decision. The model comparison therefore tests **SFT plus RL**, not the isolated causal effect of RL. [Paper §§4.2–4.3](https://arxiv.org/html/2608.07437v2#S4.S2).

P-Bench has 425 tasks, with Easy 203 / Hard 222. Difficulty is assigned using method and perturbation metadata, not an experimentally isolated reasoning axis. Inputs are questions and CSV tables, with a persistent R environment. Raw scoring checks the reject/fail-to-reject decision at alpha 0.05; Strict additionally requires a two-sided normal-score distance below 0.5. Three trials give mean pass@1 and any-success pass@3. A reported reference-like p-value is an outcome proxy; it neither proves a valid method was executed nor proves that an alternative valid analysis is wrong. [Paper §§3, 5.1](https://arxiv.org/html/2608.07437v2#S3), [released scorer](https://github.com/jmu27/FisherR1/blob/968dd38bea50102a313d7d36843aba564eabc33f/evaluation/evaluate.py).

## Statistical methods and overlap

The table below counts public task directories containing `answer_key.json` at P-Bench revision `402205db5904b45b3f1f0aca895980f712fd61d3`. Counts sum to 425. These are **encoded categories**, not a fresh expert audit of every analysis. For example, the public viewer contains joint regression-coefficient hypotheses under `chi_square_test`; `other` is not a uniquely identified method. Reproduce counts from the [Hugging Face file inventory](https://huggingface.co/api/datasets/May2222/P-Bench), using the pinned revision in the source manifest.

| Evaluation category | Tasks | Training overlap ascertainable from inspected primary materials |
|---|---:|---|
| t_test | 76 | Explicit Welch template; paired and small two-sample training tasks described in Appendix C |
| spearman_correlation | 55 | Rank-based family disclosed; exact Spearman training membership not enumerated in the primary appendix |
| ols_coefficient_test | 50 | Regression family disclosed; complete OLS template inventory unavailable |
| fisher_exact_test | 35 | No itemized training membership established |
| log_rank_test | 35 | Survival family disclosed; exact membership unresolved |
| logistic_regression | 35 | Regression family disclosed; exact membership unresolved |
| mann_whitney_test | 35 | Explicit training task, prompt examples and worked answer key |
| iv_2sls | 24 | Explicit training DGP example with instrument and endogenous treatment |
| cox_regression | 20 | Explicit Cox PH training scenario and censoring hint |
| f_test | 15 | No itemized training membership established |
| probit | 13 | No itemized training membership established |
| other | 9 | Heterogeneous; cannot map as one training method |
| mixed_effects | 7 | Explicit training prompt/scenario, nesting and repeated observations |
| kruskal_wallis_test | 6 | Rank-based family disclosed; exact membership unresolved |
| chi_square_test | 5 | No itemized training membership established |
| binomial_test | 3 | No itemized training membership established |
| tobit | 2 | No itemized training membership established |

At least **five evaluation categories covering 162/425 tasks (38.1%)** have explicit method-level counterparts in the primary training description: t-tests, Mann–Whitney, IV/2SLS, Cox, and mixed effects. This is a conservative documented lower bound, not the total overlap. The 27 training methods are not fully enumerated; neither 17/27 nor 17/17 is a defensible overlap estimate. Family-level sharing is broader. Shared R tools, question structure, alpha 0.05 and reference-p-value objectives also create alignment without any duplicated task. The mirror additionally attributes Spearman, signed-rank and Kruskal–Wallis templates to the authors; original documentation remains to be obtained.

The [dataset card](https://huggingface.co/datasets/May2222/P-Bench/blob/402205db5904b45b3f1f0aca895980f712fd61d3/README.md) lists source prefixes: `dfeep` 219, `biodsa` 173, `synth` 20, `hbiostat` 7, `medical_bio` 6. Thus “entirely real data” is an imprecise description of the released evaluation set: at least 20 tasks are explicitly synthetic. A prefix is provenance metadata, not proof of distinct datasets. Shared sources and derived variants imply dependence between tasks. No training tables are available for an independent row/hash/template overlap audit. The model card’s `datasets: May2222/P-Bench` tag must not be misread as proof of training on P-Bench: its prose labels P-Bench as evaluation and the paper asserts training exclusion.

## Public artifacts and reproducibility

Audit release snapshot: [GitHub commit `968dd38`](https://github.com/jmu27/FisherR1/tree/968dd38bea50102a313d7d36843aba564eabc33f). Availability means visible in the inspected public locations, not guaranteed complete worldwide absence elsewhere.

| Artifact | Public status and practical limit |
|---|---|
| Final 7B checkpoint | Ungated `May2222/Fisher-R1-7B`; four BF16 safetensors shards, tokenizer/config, Apache-2.0 card; 7,615,616,512 parameters (~15.23 GB weights). Metadata inspected; weights not downloaded. |
| Exact backbone identity | Model card names **`Qwen/Qwen2.5-Coder-7B-Instruct`**. Not Qwen base, Qwen-Math, Qwen3 or non-Instruct Coder. Current backbone revision is recorded, but the authors do not identify the historical initialization commit. |
| Final 14B checkpoint | Linked public release `May2222/Fisher-R1-14B`; also returned by the author’s public model listing. Not required for the pilot. |
| SFT-only / RL-only / intermediate checkpoints | Not found in the release tree or the author’s public model listing (which returns only final 7B and 14B). Ablation numbers are reported in the paper. |
| Training tasks and SFT trajectories | No released parquet corpus, task CSV collection, teacher trajectories, split manifest or task-level QC ledger found. Author dataset listing returns only P-Bench. Training shell expects user-supplied train/validation parquet files. |
| Synthetic generators | Pipeline, example and template figure in appendix; executable 27-method generators, scenario maps, parameter levels, seeds and borderline calibration code not found in GitHub. No released P-Bench curation pipeline or original expert audit logs found. |
| RL implementation | `training/fisher/{trainer.py,trainer.yaml,reward.py,reward_manager.py,r_tool.py,r_tool.yaml,main.py}`, `train.sh`, checkpoint merger and setup guidance. This is useful implementation material, not an end-to-end reproduction without data and initial SFT checkpoint. |
| SFT implementation | Hyperparameters and LlamaFactory named in appendix; no complete SFT generation/filtering/training workflow found in the release. |
| Evaluation data | Ungated P-Bench: manifest, `splits.json`, questions, CSVs and public answer keys; CC-BY-4.0 card. The card’s `token=True` example is not evidence of gating; API metadata says `gated=false`. |
| Evaluation tools | `run_benchmark.py` for an OpenAI-compatible model endpoint and persistent R subprocess; `run_pbench.sh` for three runs; `evaluate.py` for Raw/Strict metrics; `verify_pbench.py` for file/answer integrity. No serving infrastructure is required by this research stage. |
| Detailed author runs | No complete evaluation trajectories, embedding vectors, training logs or independent supplementary task suites found in the inspected release. |

### Implementation observations that affect interpretation

1. **Conclusion reward mismatch.** In [`training/fisher/reward.py`](https://github.com/jmu27/FisherR1/blob/968dd38bea50102a313d7d36843aba564eabc33f/training/fisher/reward.py), `true_reject` is `answer_key.get("true_effect_type", "") != "null"`, rather than the realized reference p-value decision. Near the significance boundary, generating effect and realized rejection can disagree. A consistency gate allows a 0.005 margin around 0.05. Without the actual training keys and historical training commit, this establishes a source discrepancy, not proof that the published model used mislabeled rewards.
2. **Format is not validity.** The reward’s format check detects think/code tags and an answer ending; it does not itself establish successful execution, estimand correctness, or valid assumptions. The released reward manager decodes prompt plus response before this check, so prompt tags may also satisfy parts of the format gate. The environment may provide additional execution context; that does not turn the reward into a full inferential verifier.
3. **Different numerical caps.** Training caps normal scores at 5; released evaluation floors p at `2.2e-16` and caps scores at 10. Exact zeros collapse with extremely small values. Keep tiny-p saturation separate from meaningful numerical accuracy.
4. **Operational advantage is substantial.** v2 §5.4 reports operational failures falling from 185/425 to 36/425 in one paired rollout; method-selection errors fall from 50 to 29. Improved completion is valuable but must be separated from inference conditional on completed execution. Conditioning alone can introduce selection bias, so retain an unconditional primary endpoint.
5. **Evaluation budget differs from a small pilot.** Released evaluation uses 20 turns and up to 4,096 new tokens per turn, temperature 0.3 / top-p 0.9. The R runner is a subprocess, not an isolation boundary. It renders each model’s chat template, supplies a tool schema and restores stop tags. A fair comparison needs equal prompts, tool results, caps and parser handling. No evaluation RNG seed is exposed by its CLI. A smaller protocol must identify itself as a bounded pilot, not a paper reproduction.

## Generalization experiments already reported

Primary-source verified in [v1 §5.4](https://arxiv.org/html/2608.07437v1#S5.S4) and [v2 §§5.3–5.5](https://arxiv.org/html/2608.07437v2#S5.S3):

| Analysis | What it establishes | What it leaves open |
|---|---|---|
| Synthetic training → P-Bench | Transfer to a separately constructed evaluation corpus, conditional on the claimed training exclusion | Shared methods, tools, answer format, task selection and reference-analysis conventions remain |
| Top-five prompt-neighbor cosine similarities using text-embedding-3-small | Evaluation prompts have lower semantic similarity than training-to-training prompts | Does not certify no contamination, no shared DGPs, or held-out method transfer; code/vectors not released |
| 7B/14B comparisons; Easy/Hard; three trials | Size and difficulty coverage, sampling variability | No randomized method holdout or isolated shift axis; trial standard deviations are not task-population confidence intervals |
| SFT-only, DAPO-only, SFT+DAPO | Authors have already tested whether stages contribute on P-Bench | The final checkpoint comparison cannot independently isolate RL from teacher distillation |
| Relaxed Strict threshold 1.0 | Sensitivity to numerical scoring tolerance | Neither threshold directly verifies inferential validity |
| v2 paired trace analysis, clean/perturbed and method breakdowns | Evidence beyond aggregate accuracy, including smaller gains under perturbations | Observational task subsets differ; not a matched causal estimate of a shift effect |

Supplementary leads from the discussion mirror (unverified against original responses; no corresponding task releases found):

| Reported extension | Reported finding |
|---|---|
| 88 held-out synthetic tasks | 7B Strict@1 78.4%, versus 47.4% on P-Bench; unmatched composition prevents a causal domain-gap estimate |
| Large-n | 49 P-Bench tasks at n≥10,000; additional 50 tasks at n=10,000–100,000; reported gains over backbone |
| Multiple testing | 30 tasks; 83.3% versus 61.1%; model size unclear in that response |
| Bayesian inference | 30 tasks; 14B numerical Bayes-factor success 91.1% versus 68.9%; evidence-direction accuracy appreciably lower |
| Threshold changes | Alpha 0.1/0.01/0.001; reported decision consistency improves; also 30 unspecified-threshold tasks |
| Practical effect interpretation | 30 tasks; 14B 63.3% versus 53.3% on interval/meaningful-effect relation |
| Dataset shift diagnostics | Meta-feature domain classifier AUROC 0.987; distinguishability alone does not identify mechanism |
| Other controls | Alternative SFT teacher, method-aware reward, and specialized baselines |

These leads prevent a defensible claim that “the authors never tested beyond single-test p-values or training sample sizes.” Primary verification remains unresolved. They also reduce the novelty of simply adding Holm correction, conjugate Bayes factors or larger tables.

## Related literature and plausible novelty

This is a targeted audit, not an exhaustive systematic review. Searches on 2026-11-29 combined Fisher-R1/statistical reasoning/hypothesis testing with RLVR, generalization, StatQA, DARE and DataMind. Primary papers were used for the comparisons below; the mirrored Fisher discussion is explicitly segregated above. Full-text method/evaluation passages were additionally inspected for StatQA, DARE, DataMind, Yue et al. and Spurious Rewards; StatEval, curriculum RL and QRData were screened at abstract level. This supports positioning, not a claim that every supplement has been exhausted.

| Closely related work | Relevant prior result / distinction | Consequence for this investigation |
|---|---|---|
| [StatQA: Are Large Language Models Good Statisticians? (2024)](https://arxiv.org/abs/2406.07815) | 11,623 applicability/selection examples; keys allow all applicable methods; statistical fine-tuning improves performance; lacks Fisher’s same full executable loop | “Statistical method selection improves with tuning” is established. Use explicit applicability and estimand scoring. |
| [DARE / RStatBench, v2 (2026)](https://arxiv.org/abs/2603.04743v2) | Distribution-aware R retrieval and 100 statistical tasks; includes held-out function/package/query-style tests; tool support improves analysis | Better R execution alone is a competing explanation. A new R-agent benchmark is not sufficient novelty. |
| [DataMind: Scaling Generalist Data-Analytic Agents (2025/2026)](https://arxiv.org/abs/2509.25084v3) | Synthetic data, trajectory filtering, mixed SFT/RL and multi-turn code execution across analysis tasks | The broad training recipe and data-agent transfer are established; its appendix also evaluates transfer to QRData. |
| [QRData (2024)](https://aclanthology.org/2024.findings-acl.548/) | 411 data-based statistical/causal questions and 290 text-only controls, evaluated with program and agent reasoning | Data-conditioned inference and separating statistical from causal reasoning already have benchmark precedent. |
| [StatEval, v2 (2026)](https://arxiv.org/abs/2510.09517v2) | Broad foundational and research-level statistical reasoning, with process-aware proof assessment | “Statistical reasoning” extends beyond hypothesis-test automation; pilot conclusions must stay narrow. |
| [Yue et al., Does RL Really Incentivize Reasoning Beyond the Base Model? (2025)](https://arxiv.org/abs/2504.13837v5) | Small-k gains can coexist with weaker high-k solution coverage; distillation can add patterns | Single-attempt transfer does not establish a new capability boundary. Teacher SFT is a material confound. |
| [Shao et al., Spurious Rewards (2025/2026)](https://arxiv.org/abs/2506.10947v2) | Some Qwen math models improve even under uninformative rewards; effects depend on model family | Reward correctness cannot be credited solely from final benchmark gains. This does not demonstrate that Fisher’s reward is spurious. |
| [Cai et al., Curriculum RL Beyond the Base Model (2026)](https://arxiv.org/abs/2606.22317) | Teacher guidance plus curriculum RL improves reported high-k coverage | Avoid categorical assertions that RL cannot expand abilities; training design and guidance matter. |

**Potential contribution:** an independent, paired evaluation that separates (a) new wording, (b) changed study design/estimand/assumptions, (c) R-workflow completion, and (d) valid inference versus matching one canonical p-value. A fixed bank of alternative valid analyses and blinded execution audits would make this more informative than another aggregate benchmark comparison. Independent generation alone is not a novelty claim. Neither unseen-method transfer nor an RL mechanism claim is currently supportable. The proposed pilot is a feasibility and effect-localization study, not a standalone publication result.

## Unresolved questions and decision

Before a claim of unseen-method generalization: obtain the full 27-method inventory, task counts, training/validation IDs, scenario/template maps and original supplementary responses. Before reproduction of RL: obtain training tasks, SFT trajectories/checkpoint, historical source revision, exact veRL dependency revision and exact backbone initialization revision, and reconcile `true_effect_type` with realized reference decisions. Before trusting reference-p agreement as inferential validity: inspect original analysis scripts, acceptable alternative procedures, variance/df conventions, sidedness, missing-data rules, and method-specific nulls.

The released final 7B checkpoint and backbone identity are sufficient to **propose** an independent inference-only pilot. Missing training data does not block that comparison, but limits it to audited task shifts rather than certified unseen methods. Original supplementary evidence is needed to finalize novelty. Check current literature again immediately before preregistration, then freeze the [protocol](fisher_r1_pilot_protocol.md) for review. **Stop here: no execution is authorized by this audit.**
