# Final bounded Phase II method qualification

Exactly one method, specified in `plan.md` and committed as `6e0e39d` before
calculations: fixed-weight stratified paired-difference t intervals with
Welch–Satterthwaite degrees of freedom. No previous method is executed or
compared, no coefficients are tuned, and no new simulation scenario or final
dataset is generated. [Report](../../docs/fisher_r1_phase2_final_method.md).

Reuses the unchanged PR #74 plan's 14 scenarios/four joint diagnostics and
count-drawing/Monte Carlo-summary helpers. Each scenario has 50,000 repetitions,
PCG64 seed 73012026 and strata 32/16/16/32/16/16. Only the one final method
is applied to those counts. The eight existing paired-table profiles are read
without rewriting them. No bank generator, trajectory scorer, resource tool
or arbitrary response-code replay is included.

Existing dependencies: CPython 3.13.12, NumPy 2.2.6, SciPy 1.16.3, pytest 8.4.2;
Node 26.14.0, WebR 0.6.1, base R/stats 4.6.0 (CPU WebAssembly, not native R).
The R runtime/Wasm hash is recorded. No installation is performed.

From the dedicated worktree, using the existing local runtime paths:

```sh
node experiments/fisher_r1_phase2_final_method/run_r.mjs /tmp/fisher-r-reference/node_modules/webr/dist/webr.mjs
UV_CACHE_DIR=/tmp/fisher-preservation-uv-cache uv run --offline --no-project --python /tmp/fisher-cpu-venv/bin/python python -m experiments.fisher_r1_phase2_final_method.check
UV_CACHE_DIR=/tmp/fisher-preservation-uv-cache uv run --offline --no-project --python /tmp/fisher-cpu-venv/bin/python python -m pytest tests/test_fisher_r1_phase2_final_method.py -q
```

The bridge writes only the new directory's `r-intervals.tsv`/`r-runtime.json`;
the Python command writes only its `results.json`. R expands individual paired
differences and uses `var`/`qt`; Python uses count moments and SciPy `stdtrit`.
Zero total variance is non-estimable and returns [-1,1], as specified before
output. Monte Carlo Wilson intervals measure simulation uncertainty, not
experimental-effect uncertainty. Approximation and sparse-boundary limitations
are retained in the report, including zero power at deterministic opposition.

`results.json` records source hashes using paths relative to the parent of the
dedicated worktree (with its directory label); those labels are provenance,
not paths used to access another checkout. Numerical results reproduce with
the pinned dependencies; labels/version metadata may differ in another clone.
Neither the previous interval method nor the previous qualification's main
routine is invoked by imports. No source or artifact from PR #74 is changed.
