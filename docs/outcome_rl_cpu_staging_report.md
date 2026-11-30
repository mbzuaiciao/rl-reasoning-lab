# Outcome-RL operational amendment and CPU staging

November 30, 2026 · Base main `f6989d9` · Investigator-approved CPU phase only.

**CPU staging PASSED; GPU execution remains BLOCKED.** The investigator approved a two-device-GPU-hour operational ceiling and bounded CPU checkpoint/environment staging in this chat. Both private CPU jobs completed. No GPU allocation, model inference, optimizer construction/updates or training occurred or is authorized. The larger budget does not establish resource-release enforcement or GPU compatibility.

## Budget amendment and unchanged science

[operational_amendment.json](../experiments/outcome_probe/operational_amendment.json) records the approval and the 7,200-device-second budget. The effective configuration overlays only `limits.device_gpu_seconds`; the free-quota threshold becomes two device-hours. With two allocated T4s, the hard wall ceiling is 3,600 seconds from provider allocation start through confirmed resource release, including idle cards and bootstrap. The work cutoff remains 120 seconds before that deadline and the admission forecast retains 25% contingency. Cancellation/release evidence is still mandatory; the approval flag for GPU execution remains false.

The original [freeze](../experiments/outcome_probe/freeze.json), original on-disk [configuration](../experiments/outcome_probe/config.json), 16 prompts/development references, model revision, seeds, reward R_B=D, D/E/F semantics, training settings and all feasibility criteria are byte-for-byte unchanged. The amendment pins the original freeze digest and the amended budget-helper source separately, instead of rewriting historical hashes. Tests compare the effective configuration with the original after changing only the device-time limit. No scientific workload or retry budget is added.

## Checkpoint staging result

The private [checkpoint CPU notebook](https://www.kaggle.com/code/chingchao/outcome-probe-cpu-checkpoint-verification/1) verified the existing official Kaggle artifact `qwen-lm/qwen2.5/transformers/1.5b-instruct/1` against `Qwen/Qwen2.5-1.5B-Instruct@989aa7980e4cf806f80c7fef2b1adb7bc71aa306`. The approved fallback was **not needed**. No model weights were downloaded to this workstation or copied into the CPU notebook's working output.

All nine approved files match the pinned upstream identities. The weight file matches SHA-256 `dd924a11b4c220f385b51ffa522daea7c9f3d850e31b162bb5661df483c6d3ee`; non-LFS files match their upstream Git blob identities, and their SHA-256 digests are recorded for subsequent staging. The verified snapshot contains **3,098,971,928 bytes** (2.886 GiB). Script execution took **27.04 seconds**; working output before its final receipt was only 1,184 bytes. This timing excludes provider setup/attachment preparation and is not a GPU load-time measurement.

[Checkpoint receipt](../experiments/outcome_probe/staging/receipts/checkpoint/checkpoint-receipt.json) and [manifest](../experiments/outcome_probe/staging/receipts/checkpoint/checkpoint-manifest.json) retain exact identities, sizes and the source path. Original and FP16-cast tensor finiteness are checked during the environment phase without constructing a model.

## Environment staging and compatibility

The private [environment CPU notebook](https://www.kaggle.com/code/chingchao/outcome-probe-cpu-environment-staging/1) uses standard CPython, `venv`, pip and tar. It attaches the verified checkpoint and receipt; it does not implement a trainer, scheduler or resource controller.

Interpreter: CPython **3.11.14**, python-build-standalone build **20260211**, Linux x86-64 GNU. The 31,215,121-byte archive is checked against SHA-256 `1fb6a89daa750f7eff00eb65d901c3c236713812eb9c8c7e07ecdfcd78203c8e` before extraction. Direct pins remain Torch 2.8.0/CUDA 12.8, Transformers 4.56.2, PEFT 0.17.1, TRL 0.22.2, Accelerate 1.10.1, Datasets 4.1.1, NumPy 2.2.6 and SciPy 1.16.3.

Pip resolves only binary wheels on the actual Linux/Python target. Every wheel is independently checked against its PyPI release metadata; the full closure is then installed offline with `--require-hashes`. No source compilation, core-pin substitution or optional training infrastructure is introduced. The receipt records the complete closure, wheel URLs/digests, `pip check`, imports and argument-name compatibility. Tokenizer checks use the exact frozen message lists and native template with no model forward pass or generation.

**Environment result: CPU_ENVIRONMENT_STAGED_AND_VERIFIED.** All eight direct package versions match their pins; Torch reports CUDA build 12.8 and zero available CUDA devices. `pip check` reports no broken requirements. The complete dependency closure contains **61 verified wheels**. The receipt records Linux x86-64/glibc 2.39, actual argument-name availability in `GRPOConfig`, and successful `LoraConfig` construction only—no trainer/model/optimizer was constructed.

All 16 native rendered prompts pass: lengths **199–214 tokens**, below the unchanged 1,024-token cap. Native EOS is 151645; pad is 151643. Rendered-text hashes, individual lengths and package versions match after archive restoration. CPU tensor checks visited **1,543,714,304 parameter values**: zero nonfinite BF16 source values and zero nonfinite FP16-cast values; maximum source absolute value 316. This does not establish FP16 activation/gradient stability or behavioral equivalence. Peak RSS during the initial compatibility/cast check was **4,012,994,560 bytes** (3.737 GiB), not GPU memory.

| Measured artifact/footprint | Bytes | GiB |
|---|---:|---:|
| Verified checkpoint, mounted read-only | 3,098,971,928 | 2.886 |
| Complete 61-wheel download | 4,066,199,494 | 3.787 |
| Installed Python + environment | 7,350,931,833 | 6.846 |
| Verified environment archive | 4,115,482,119 | 3.833 |
| Largest observed working-tree footprint | 11,466,549,281 | 10.679 |
| Largest observed controlled scratch-tree footprint | 4,097,414,615 | 3.816 |

The archive is `probe-runtime.tar.gz`, retained in the private Kaggle version-1 output; it was not downloaded to this workstation or committed. Its SHA-256 is `d3751604772259d1419065574843f3291d7c4b3bc879621de394789d1eeec8d9`. Verify that digest before any later extraction. The mounted checkpoint remains the verified official Kaggle artifact, with its separate manifest.

CPU script wall time was **1,051.43 seconds** (17.52 minutes), excluding provider provisioning/export. Individual phases: download 192.68 s, installation 99.15 s, dependency check 2.17 s, initial import/tokenizer/cast check 49.67 s, archive creation 543.35 s, archive restoration **83.01 s**, and restored import/tokenizer check **17.73 s**. Staging and compression are completed CPU preparation, not work to repeat during a GPU allocation.

[Full environment receipt](../experiments/outcome_probe/staging/receipts/environment/environment-receipt.json), [wheel provenance manifest](../experiments/outcome_probe/staging/receipts/environment/wheel-manifest.json), [hash-locked dependencies](../experiments/outcome_probe/staging/receipts/environment/requirements-lock.txt), [initial compatibility result](../experiments/outcome_probe/staging/receipts/environment/compatibility.json), [restored result](../experiments/outcome_probe/staging/receipts/environment/restored-compatibility.json) and [dependency-check output](../experiments/outcome_probe/staging/receipts/environment/pip-check.log) contain the actual results. No core-pin changes or dependency repairs were needed.

The fixed-prefix environment is built for `/kaggle/working/probe-runtime`, archived, removed, restored at the same prefix, and import/tokenizer checks repeated. The archive is not claimed relocatable to an arbitrary prefix. Approved checks enforce a 12-GiB unpacked-runtime allowance, 5-GiB archive ceiling, 18-GiB working-tree limit and 6-GiB controlled download-tree limit. Size samples are phase-boundary observations, not a continuous measurement of all platform or package-manager temporary storage. No space expansion is authorized by a failed bound.

The standalone workstation `probe` validator still reports its preparation-only native-token state; it does not load the remote tokenizer artifact or promote GPU admission flags. The measured native-token result is the separate CPU staging receipt above. GPU execution remains disabled even though that CPU check now passes.

## Provenance, limits and remaining admission blockers

[Submission provenance](../experiments/outcome_probe/staging/receipts/submissions.json) records notebook versions, uploaded source SHA-256 values, timeouts and image digests. Persisted platform metadata verifies both submissions were private, GPU=false, TPU=false, machine shape `None`. The uploaded source bytes match the published staging scripts. [Authorization](../experiments/outcome_probe/staging/receipts/authorization.json) records the boundary between this CPU phase and a future GPU decision. Large binary artifacts remain on Kaggle; only compact receipts/manifests/log evidence belong in the PR.

[Evidence manifest](../experiments/outcome_probe/staging/receipts/evidence-manifest.json) supplies SHA-256 digests of the retained receipts, locks and submitted metadata. Dependency resolution is frozen by the returned complete lock; subsequent builds must not silently select newer transitive versions. No bitwise reproducibility claim is made for rebuilding a tar archive with different timestamps.

The [terminal resource audit](../experiments/outcome_probe/staging/receipts/terminal-resource-audit.json), checked at 14:36 PST, confirms both CPU notebooks COMPLETE with no failure message, **zero GPU quota delta**, zero GPU time reserved and paid scaling disabled. Reported remaining quota was 26.4533 provider quota-hours; it is not automatically a device-hour conversion. No paid compute was used. A new quota check remains mandatory immediately before any future run.

The two-hour envelope allows `(3600−120)/1.25 = 2784` seconds of forecast work on two allocated T4s before any elapsed allocation time. Maximum output alone takes about 736 seconds at the historical unrelated 16.7 tokens/s or 1,536 seconds at an unmeasured 8-token/s scenario. That leaves roughly 2,048 or 1,248 seconds respectively for other work. These rates are scenarios, not measurements of this candidate.

Using the measured CPU restore/import checks and checkpoint verification as an illustration gives about **128 seconds** (83.01+17.73+27.04), before provider bootstrap, artifact attachment/archive hashing and actual GPU work. In the 8-token/s scenario that would leave roughly **1,120 seconds** of unmargined allowance for other work; it is not a proven upper bound on setup or throughput. The larger envelope is operationally plausible, but a conservative end-to-end forecast is still not established.

CPU import/restoration/tokenizer timings cannot bound GPU initialization, 16-row generation memory, FP16 activations, gradient-scaler behavior, two backward/update steps or adapter change/reload. Those remain unverified; no model was constructed merely to close these gates. A conservative end-to-end admission forecast remains necessary before allocating resources. Native prompt lengths reduce uncertainty about input size; they do not justify changing the frozen caps or workload.

Resource release remains a separate blocker. Existing Kaggle timeout and cancel-session facilities have not established an allocation-start-based release guarantee with ≤60-second latency. The 120-second cooperative reserve cannot interrupt a hung CUDA call or release a provider allocation. A verified external/provider mechanism and terminal quota/release audit remain required; this PR builds no orchestration and authorizes no GPU run.

## Validation and review boundary

**124 CPU tests pass**, covering the amended quota threshold, one/two-device work deadlines, exact forecast boundary, unchanged scientific configuration/original freeze, continued hard-stop blocking, CPU-only staging metadata and real receipt/lock/source consistency. Existing verifier tests remain unchanged. Targeted lint/format, parent/child staging-source syntax and no-model/optimizer-call checks pass; the exact submitted checkpoint script is linted with B904 excluded (implicit exception context in its fallback size guard). The full research suite is excluded because it includes unrelated dataset generation/calibration. No frontend or historical experiment changes are included.

No applicable repository or parent `AGENTS.md` was found; the current host file was read and empty. This is CPU operational evidence, not training feasibility or a scientific hypothesis result. Stop for investigator review. The included Codex allowance is not exposed to the tools; no exhaustion signal or paid-credit purchase/top-up was observed.
