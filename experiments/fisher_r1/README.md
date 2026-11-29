# Fisher-R1 CPU dataset preparation

This directory contains generator specifications, a base-R reference script, a small CPU-only WebR bridge, frozen scoring criteria, and `bank_v1/`. It contains no model runner, serving code, weights or model outputs.

`bank_v1` is a **content-frozen, CPU-validated candidate awaiting human statistical review**. It is not certified ready for inference. The original audit is in [docs](../../docs/fisher_r1_research_audit.md); construction findings and unresolved issues are in the [preparation report](../../docs/fisher_r1_dataset_preparation.md).

Only `bank_v1/public/` is suitable for a later model-visible mount. Each opaque task directory contains `dataset.csv` and `question.txt`. Keep all of `private/`, the generator, reference scripts, tests, docs, and the freeze manifest outside the future agent's filesystem. This repository layout is separation of artifacts, **not** an implemented security boundary.

`private/tasks.json` maps the 96 task IDs to 32 instances, four motifs and A/B/C variants. `generation.json` records parameters and SeedSequence entropy. C is a reversible renaming plus row/column reversal of B; no additional data draw is made. `references.json` records R anchors, independent Python formulas, secondary Python checks, equivalent R analyses, and decisions from realized reference p-values. `validation.json` includes null calibration and per-task diagnostics. `human_review.csv` lists all 32 designs; every review is pending. `freeze.json` hashes every bank file and the preparation/scoring sources.

## Reproduce on CPU

Use a separate temporary Python environment with `requirements-cpu.txt`, and a Node installation with `webr@0.6.1`. The preparation used Python 3.13.12, NumPy 2.2.6, SciPy 1.16.3, WebR 0.6.1 with base R/stats 4.6.0, and the Node version and R Wasm hash recorded in `private/r_runtime.json`. WebR's local npm distribution runs R on CPU; no browser or service is launched. These commands prepare references, not model inference.

```bash
uv venv /tmp/fisher-cpu-venv --python 3.13
uv pip install --python /tmp/fisher-cpu-venv/bin/python -r experiments/fisher_r1/requirements-cpu.txt
npm install --prefix /tmp/fisher-r-reference --ignore-scripts --no-audit --no-fund webr@0.6.1
/tmp/fisher-cpu-venv/bin/python experiments/fisher_r1_dataset.py generate /tmp/fisher-bank-reproduction
node experiments/fisher_r1/run_reference.mjs /tmp/fisher-bank-reproduction /tmp/fisher-r-reference/node_modules/webr/dist/webr.mjs
/tmp/fisher-cpu-venv/bin/python experiments/fisher_r1_dataset.py validate /tmp/fisher-bank-reproduction
/tmp/fisher-cpu-venv/bin/python experiments/fisher_r1_dataset.py freeze /tmp/fisher-bank-reproduction
/tmp/fisher-cpu-venv/bin/python experiments/fisher_r1_dataset.py verify experiments/fisher_r1/bank_v1
```

Generation refuses existing directories. Reference/validation tools refuse to overwrite a bank with a freeze manifest. Source or artifact changes invalidate verification. Frozen sources must not be reformatted without a versioned amendment. The freeze manifest cannot hash itself: record its digest in any review/approval attestation and use Git history to anchor it. Runtime provenance files can differ across Node/Python installations; public data, questions, task mapping and generator configuration are byte reproducible under the pinned dependencies. Native R can source `reference.R` with `bank_root` defined, but this release's recorded cross-check used WebR; don't replace its provenance with a claim of native R execution.

Reviewers should create a separate signed review record keyed to the freeze digest, rather than editing the frozen pending-review sheet. If scientific review changes questions, references, admissible procedures or interpretation criteria, publish a new bank version and preserve this candidate. No resampling to obtain desired p-values and no changing tasks after model outputs.

## Numerical conventions

All analyses are two-sided, use all complete rows, and reject iff p < 0.05. Reference p-values, estimates, test statistics and df were cross-checked with tolerance `1e-8 + 1e-6*abs(reference)`. Admissible equivalent calculations are in `scoring.json`; they are numerical implementation equivalences pending expert approval, not an exhaustive set of valid statistical procedures. A new defensible procedure requires adjudication, not an automatic method-error label.

Fisher uses probability-ordered conditional hypergeometric tails, not twice a one-sided tail. Exact McNemar conditions on discordant pairs and uses the two-sided Binomial(0.5) test (p=1 if no discordants). Their stored count statistics are, respectively, events in arm 0 and 0→1 transitions. For association tasks, the stored statistic is the equivalent t statistic, including Spearman's average-rank correlation with n−2 df. R's native Spearman S statistic is not the stored field. R uses `exact=FALSE, continuity=FALSE`; ties are retained. The finite-sample guarantee of a generic zero-rank-correlation test is not assumed: null calibration is assessed under this bank's independent ordinal Gaussian-copula construction.
