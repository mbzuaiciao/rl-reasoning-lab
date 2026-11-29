# EXP-020B · Cache-corrected feasibility protocol

[Issue #29](https://github.com/mbzuaiciao/rl-reasoning-lab/issues/29) authorizes one
corrective follow-up to the merged EXP-020 pilot, whose INCONCLUSIVE status and
all scientific artifacts remain unchanged. This is not independent replication:
production would reuse the exact 24 graphs, rendered prompts, scorer, binary
rewards, stochastic parameters, seeds, ordering and 192-response maximum.

## Fixed correction and runtime

Reuse cached SmolLM3-3B revision `a07cc9a04f16550a088caea529712d1d335b0ac1`,
tokenizer/template/date pins, CPU FP32, four intra-operation threads, one
inter-operation thread, deterministic algorithms and SDPA from EXP-020.
Verify the existing model manifest's hashes and runtime equality locally before
loading. No downloads, dependency changes, dtype/model substitution, batching,
cloud jobs, training or Stage 2. Read applicable ancestor/local instructions
(none found beyond the empty local Codex AGENTS.md) and the merged original
protocol, runtime addendum/freeze, runner, reports and raw/replay artifacts.

The only production generation change is explicitly passing
`use_model_defaults=False, use_cache=True` to both configuration resolution and
`generate`. Verify the entire resolved configuration equals the supplied
`GenerationConfig`, including `use_cache=True`, before every call. Reuse the
original sampler directly through a small adapter; never edit the frozen runner.
Outputs and exclusive one-attempt locks live only in `exp20b` namespaces.

The installed SmolLM3 implementation creates a DynamicCache when enabled and
updates it in all attention layers, including layers without rotary embeddings.
Its pinned config uses full attention, not sliding windows. Check actual cache
behavior; source inspection alone is insufficient. No implementation fallback,
optimization sweep or alternate cache/backend is allowed if the check fails.

## One smoke preflight, at most three completions / 300 seconds

Freeze code, this protocol and `experiments/exp20b/smoke_fixture.json` before the
smoke test. The separate non-graph prompt asks for an object list, with neutral
filler padded deterministically before inference to exactly 233 tokens, the
longest production prompt. It uses the same non-thinking checkpoint template and
fixed date, but no production graph, seed or answer. Seeds are 290001–290003.
Use the original sampling settings, with forced generated lengths **8, 64, 256**
(`min_new_tokens=max_new_tokens` in smoke only) to probe short, medium and capped
responses without relying on early EOS. Forced-length outputs are performance
probes, never reward samples. Three lengths are a fixed diagnostic, not a sweep.

The single 300-second wall deadline starts before runtime setup/model load and
covers all three calls. Checkpoint hash verification precedes the timed phase.
Retain raw smoke outputs, token IDs/counts, per-call wall time, resolved settings,
forward traces and any interrupted active call. No retry or resume. An exclusive
preflight-attempt record prevents a second smoke run.

Forward hooks must show one full prefill followed by single-token inputs;
nonempty past key/value state must be passed back using the same cache object,
all 36 layers must grow by one token per incremental forward, and small
fingerprints of the first cached key/value prefix must remain unchanged. Record
per-forward input length, cache identity/lengths and wall time. Require at least
two forwards in every completed probe. These hooks are smoke instrumentation
only; production has no hooks or altered decoding. Any missing/incorrect cache
state, model limitation, timeout or error makes preflight **BLOCKED**.

## Prespecified conservative projection and preflight gate

Measure the maximum first-forward (prefill) time and the slowest per-token cost
across the three probes. Per-token cost is `(call wall time - first forward
wall time) / (generated tokens - 1)`, retaining sampling/hook overhead. Estimate:

`load_seconds + 60 + 1.25 * (192 * max_prefill_seconds + 192 * 256 * slowest_decode_seconds)`.

This full-cap projection budgets all 192 responses at the original maximum
length, uses worst observed smoke timing, adds 25% headroom and 60 seconds for
tokenization, serialization/fsync and other overhead. It is deliberately
conservative; a small smoke test is not a runtime guarantee. Also report a
contextual shorter-workload projection (seven 64-token responses and one capped
256-token response per eight-draw group) using the same overhead, without using
it to relax the gate or run further probes. No post-smoke threshold changes.

Preflight PASS requires all three probes complete within 300 seconds, correct
resolved settings and demonstrated cache reuse in every probe, and the full-cap
projection at most **1,800 seconds**. Otherwise stop **BLOCKED**. Missing timing
for an interrupted probe is not fabricated or extrapolated as a passing result.
Recommend a separately approved GPU inference path with the same pinned weights
and fixtures; never allocate a GPU automatically.

## Conditional production and final stopping rule

Only after PASS, commit the measured preflight receipt and corrected runtime/
code/protocol/fixture identity before production. Start exactly once at the first
original graph and first seed. The original sampler receives only the cache
adapter; retain the same 256-token cap, parameters, no batching, and all rewards.
Start a fresh 1,800-second deadline before setup/loading, journal raw results
incrementally, and stop on completion, deadline or error. No retry, resume,
selective exclusion or pooling with EXP-020. An incomplete production run is
INCONCLUSIVE.

Apply the unchanged gate only when all 24 groups finish: at least 8/24 mixed
reward groups, at least 4/8 mixed groups within one difficulty band, and at least
144/192 parseable completions. Report GO or NO-GO only for a complete run,
including per-group population variance/standardized advantages, band counts,
path/format outcomes, stops and elapsed time. Cache changes can change numerical
sampling outcomes despite reused seeds; this is a corrective rerun, not a new
replication or evidence of RL efficacy. GO permits only recommending a separately
approved base vs rejection-sampling SFT vs GRPO issue. Stop after the endpoint.
