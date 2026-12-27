# Issue #88 checkpoint — not frozen, no inference started

December 1, 2026 (America/Los_Angeles).

Task: https://github.com/mbzuaiciao/rl-reasoning-lab/issues/88

Paused before implementation/inference because the account's included five-hour allowance was already 98% used (weekly 76%) when checked. `ordinaryUsageAllowed` was true at that check; this is a precautionary checkpoint before exhaustion, not a claim exhaustion was observed. Paid credit balance was unchanged from Issue #84's checks. No purchase, refill, reset, model download, model execution, smoke decode, GPU, cloud compute, training or dependency installation occurred. No PR has been opened for this incomplete implementation.

## Completed preparation

- Persistent RLVR worktree was clean. Fetched main and created `codex/rlvr-issue88-counterfactual` from `0265773`; prior research branches/results remain preserved.
- No AGENTS.md found by repository search including hidden paths or filesystem-ancestor checks. `/Users/xq/.codex/AGENTS.md` was read and empty.
- Read Issue #88 in full and reviewed `docs/outcome_rl_evidence_design.md`, `docs/qwen3_fresh_screen_results.md`, `docs/field_reward_retrospective.md`, `docs/exp19_partial_navigation_protocol.md`, plus EXP-014/015/019 runtime code and qualified R reference bridge.
- Cached requested model symlink exists at `/Users/xq/.cache/huggingface/hub/models--unsloth--Qwen3.5-4B-GGUF/snapshots/e87f176479d0855a907a41277aca2f8ee7a09523/Qwen3.5-4B-UD-Q4_K_XL.gguf`, targeting blob `b252c5610a42ca82d20fe2a12813e9d069eed89292907e26c783eeb0bc961bc7`. Actual file hash verification remains pending.
- `llama-server` was not on PATH; executable location/build verification remains pending. Historical EXP-019 log confirms the requested GGUF path and a private Unix socket, but historical evidence is not current runtime admission.
- Existing CPU Python environment: `/private/tmp/fisher-cpu-venv/bin/python`; existing WebR module: `/private/tmp/fisher-r-reference/node_modules/webr/dist/webr.mjs`. No packages installed.

## Remaining work before any inference

Read current issue/instructions and check included allowance before resuming. Preserve PRs #83/#85 and their NO-GO results. Synchronize main again without discarding this checkpoint.

Construct exactly eight development-only families and their 24 standalone prompts. Four discordant families (two each direction), four concordant (two both reject, two both fail). Balance original method within classes and overall; independently counterbalance candidate order, fixed within each triplet. Relevant switch changes only design; irrelevant switch changes names/context only. Use coherent displayed equal-size positive-variance summaries and plausible correlation; candidates supply labelled pooled/paired p-values far from .05. Independently cross-check using existing qualified formulas and R machinery. No model-based task selection.

Freeze strict four-combination response syntax (surrounding whitespace only), M/D/J/H/I semantics, fixtures/prompts/oracles, seeds, call order and stopping gates in a commit before inference. Test all valid combinations and invalids, label/order balance, transformations, reference agreement and evaluation counts. No design or fixture is frozen by this checkpoint.

Reuse existing local Unix-socket runtime tools with minimal new runner/evaluator. Verify cached GGUF bytes and llama.cpp build 2a66703. Note: EXP-015 `local_server` has a separate startup timeout and EXP-019 starts its pilot clock after smoke; Issue #88 instead requires a single **900-second total wall clock including startup, smoke and sampling**. Do not copy the old timing semantics unchanged. Enforce deadline during startup/rendering/completion and terminate the owned server on exit. Preserve partial results and infrastructure errors with no retry.

CPU only: four threads, zero GPU layers/no operation offload, native template/reasoning off, context 1024, temperature .8/top-p .95/top-k 0, max 24 generated tokens. Four distinct fixed seeds per family, matched by slot across triplet variants; 96 planned stateless completions in frozen interleaved order; no prompt caching or resampling. Verify rendered lengths before sampling. At most one unrelated smoke decode if needed for admission, excluded from results.

Report raw text, stop/format, M/D/J/H/I, seeds/provenance, per-prompt vectors, nonconstant D/H counts, equal-D valid-response pairs distinguished by M/H, and family/matched-slot relevant/irrelevant metrics distinguishing wrong invariance from correct invariance. Treat eight families as units and matched slots descriptively. Fixed GO gates: all 96 returned; >=87 valid; planned-response J rate .20–.90 inclusive; >=6 nonconstant D and >=6 nonconstant H groups; >=4 equal-D/M-distinguished groups across >=3 families. Complete failure = NO-GO; incomplete/infrastructure failure = INCONCLUSIVE/BLOCKED. No automatic continuation on any outcome.

Run focused CPU checks; preserve all results including negative findings; add concise report and open PR targeting main, then stop for investigator review. No model downloads, alternate backend/model, GPU/cloud/paid API, training, tuning, new dependencies, shared infrastructure/frontend or Fisher-R1 edits. Do not purchase/refill/reset paid Codex credits.
