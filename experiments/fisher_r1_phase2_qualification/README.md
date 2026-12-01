# Phase II CPU qualification, Issue #73

Development-only checks: eight deterministic eight-row fixtures, eight fixed
six-stratum paired-table profiles, Gaussian analytic power, and the finite
scenario list in `plan.json`. These are not experimental datasets or model
responses. No final bank, trajectory scorer, runtime or controller is included.

`plan.json` was committed as `e14a461` before fixture construction/calculation.
It proposes Newcombe method 10 within strata and MOVER across strata in place
of PR #71's unqualified profile optimizer. It also proposes separate decision
and evidence reporting. **The interval candidate fails coverage qualification.**
The subsequent Hoeffding diagnostic is explicitly post-failure; it does not
change the plan's gates or rescue a GO. See the [report](../../docs/fisher_r1_phase2_qualification.md).

Existing environment: CPython 3.13.12, NumPy 2.2.6, SciPy 1.16.3,
pytest 8.4.2; WebR 0.6.1 with base R/stats 4.6.0, Node 26.14.0.
No dependency was installed. R is WebAssembly on CPU, **not native R**.
The runtime/Wasm digest is in `r-runtime.json`. Numeric references use scalar
Python means/variances and the incomplete-beta t-tail identity versus R's
`t.test`/`pt`. Gaussian power uses SciPy `nct` versus R noncentral `pt`.
The conservative fallback's exact power uses Python trinomial convolution
versus an independent R sum over a binomial discordance count and conditional
binomial direction count. `results.json` hashes its source/input/R evidence.

Run from the dedicated worktree using explicit existing paths (substitute
equivalent preinstalled paths if needed; no automatic downloads):

```sh
UV_CACHE_DIR=/tmp/fisher-preservation-uv-cache uv run --offline --no-project --python /tmp/fisher-cpu-venv/bin/python python experiments/fisher_r1_phase2_qualification/check.py prepare-development
node experiments/fisher_r1_phase2_qualification/run_r.mjs /tmp/fisher-r-reference/node_modules/webr/dist/webr.mjs
UV_CACHE_DIR=/tmp/fisher-preservation-uv-cache uv run --offline --no-project --python /tmp/fisher-cpu-venv/bin/python python experiments/fisher_r1_phase2_qualification/check.py qualify
UV_CACHE_DIR=/tmp/fisher-preservation-uv-cache uv run --offline --no-project --python /tmp/fisher-cpu-venv/bin/python python -m pytest tests/test_fisher_r1_phase2_qualification.py -q
```

The preparation command rewrites only the tiny development fixture CSVs.
`qualify` writes only `results.json`; the R bridge writes the four TSVs and
runtime provenance. All paths are fixed to this qualification directory.
No private account or archive evidence is read. Simulation uses PCG64 seed
73012026, 50,000 independent repetitions per scenario, fixed six-stratum
sample sizes 32/16/16/32/16/16 and no adaptive selection. Monte Carlo intervals
are Wilson intervals on simulation-event frequencies, not model-effect CIs.
Independent endpoint simulation and one shared-uniform coupling are illustrative,
not assumed observed joint distributions. The plan's `decision_ceiling` joint
case actually specifies zero decision advantage and low discordance with an
even concordant split; **its marginals are not near a ceiling**. Actual high
marginals are checked separately in `null_near_ceiling` coverage. This labeling
limitation is preserved rather than changing the scenario after results.

`report_checks.py` is a development parser/reference-agreement prototype only.
It cannot approve N without execution provenance or approve T/C/E/X from text.
All test report strings are hand-authored adversarial fixtures. Unknown outcome
bounds retain the full planned denominator and are checked by enumerating small
completion sets. No model output or Phase I judgment is scored.
