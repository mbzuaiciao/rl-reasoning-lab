# Scorer implementation amendment v1.0.1

Investigator review of [PR #77](https://github.com/mbzuaiciao/rl-reasoning-lab/pull/77)
identified that `math.isfinite` converts JSON integers to binary64 and can raise
`OverflowError` for values such as `10**400`. Before correction the crash was
reproduced in report parsing, direct number comparison, and `evaluate`'s
independent p-value check (including when an earlier invalid field prevented
the report-wide predicate from reaching p).

This implementation-only correction routes all three checks through one
strict int/float finite predicate. It retains boolean/type rejection and
ordinary finite/nonfinite behavior and catches only `OverflowError`, returning
false. An overflowing reported number is invalid numerical reporting, not a
scorer failure. An unaffected unique decision remains observable. The same
guard protects reviewed execution-number inputs. No exception is converted
into a passing report or numerical-tolerance exemption.

Scientific protocol/bank version **1.0.0** is unchanged: no scoring criterion,
tolerance, reference, dataset, prompt, endpoint, reviewer rule or statistical
method changes. This is effective scorer release **1.0.1**. Runtime execution
remains unauthorized. No dataset generation, statistical reference replay,
model inference or GPU/cloud action is part of this amendment.

The original `freeze.json` is preserved byte-for-byte, SHA-256
`9c0edc2670adc3296385d4e35075b595b353356e0d6ddf3f60e80c19f9bb2139`.
The original scorer is preserved as `original-v1.0.0-scoring.py.txt`; its hash
must match the original manifest. It is an archival snapshot, not the live
scorer. The original live-tree verifier correctly detects that the current
scorer differs from v1.0.0. For the current corrected release, use the new
read-only amendment verifier instead of rewriting that original manifest:

```sh
UV_CACHE_DIR=/tmp/fisher-preservation-uv-cache uv run --offline --no-project --python /tmp/fisher-cpu-venv/bin/python python -m experiments.fisher_r1_phase2_v1.amendments.v1_0_1.verify
```

`amendment.json` binds the exact parent manifest, old scorer snapshot, corrected
scorer hash, new regression tests, verifier and this document. Verification
checks every original file: the original version is reconstructed with its
archived scorer, and the corrected version permits exactly one scorer-hash
override. Every other original artifact and the model-input allowlist must
still match. The amendment manifest cannot hash itself; its digest is recorded
in the PR description. Historical v1.0.0 qualification/test records are not
rewritten to claim they included these new tests.

Focused regression cases cover signed oversized integers in each of the five
numeric report fields, direct comparisons, all execution-number fields, the
independent p path after short-circuiting, and existing finite/type behavior.
The affected original 26 tests and the new tests are run together; no completed
dataset generation or R/statistical qualification is rerun. Stop for
investigator review of the updated existing PR.
