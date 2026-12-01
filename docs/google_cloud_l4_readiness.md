# Google Cloud single-L4 readiness — Issue #80

December 1, 2026 (PST). **BLOCKED for proposing execution of an L4 qualification.** Project access, billing association and quota were verified by CLI; the investigator has manually confirmed **$80 available promotional credit**, its expiration schedule and displayed usage scope. Specific SKU eligibility/actual offsets, account-wide charges, budget alerts and backend qualification remain unresolved. No provisioning or execution is authorized by this memo. The investigator explicitly superseded the wait for RLVR release for this read-only assessment only, citing a temporary weekly Codex recharge expiring at 14:49 PST. RLVR remains independent; its active attempt is not a completed result or reusable authorization.

Assessment base: main `bed5ac824e8bab27ed62f222f736ac6a8cc729ca`. An isolated documentation branch preserves the integration checkout's existing untracked evidence and both research worktrees. No repository/ancestor AGENTS.md was found; the host AGENTS.md was empty. The privately supplied October 20 handoff was checked against live CLI responses. Private identifiers, credentials and raw account evidence are excluded from this PR.

## Dated read-only evidence

Authenticated `gcloud` observations on December 1, approximately **12:00–12:05 PST (20:00–20:05 UTC)**:

| Check | Observation and limit |
|---|---|
| Identity/configuration | Existing active `sgx` config and active CLI operator match the private handoff; configured research project matches. Every cloud resource query explicitly selected this configuration and project. No account/config switch. |
| Billing | Research project still reports `billingEnabled=true` and the expected credit-bearing association. Direct account describe succeeds: open, currency USD. This establishes neither available credit nor charge eligibility. |
| Reusable compute | Project-wide instance, persistent-disk and reserved-address lists each return empty. No VM/disk to restart or reuse was found. This is not an account-wide inventory of every Google Cloud service. |
| Permissions | Project IAM policy lists the operator as Owner. Billing account metadata is readable, but listing its linked projects returns permission denied. End-to-end provisioning, service-account attachment, organization-policy and shutdown permissions were not exercised. |
| Iowa quota | `us-central1` is UP; `NVIDIA_L4_GPUS` limit **1**, usage **0**. Global `GPUS_ALL_REGIONS` limit **1**, usage **0**. Regional CPU limit 200/usage 0, standard disk 4,096 GiB/0, SSD 500 GiB/0 and in-use addresses 8/0. No separate G2 CPU metric was returned. Refresh quotas before any later proposal. |
| Advertised machine availability | Machine-type and accelerator-type lists advertise `g2-standard-8` / `nvidia-l4` in **us-central1-a, -b, -c**: 8 vCPUs, 32 GiB host RAM, one L4. These catalog responses and quota do **not** establish live capacity. No reservation/test VM. |
| Budgets and account usage | Budget list fails with **SERVICE_DISABLED** for the Billing Budget API in the selected project; it was not enabled. Linked-project inventory is denied. Current account-wide consumption, pending charges and budget alerts remain unverified. |

The commands used only configuration/auth inspection, billing describe/list, compute inventory/quota/catalog reads and project IAM-policy read. No cloud create/start/stop/delete, billing/IAM mutation, API enablement, model/artifact transfer or dependency installation occurred. The initial assessment obtained no billing-console evidence directly. The credit update below uses the investigator's manual confirmation; no Chrome access, repeated cloud checks or additional infrastructure was used for this update.

## Promotional credits: investigator-confirmed evidence and remaining gaps

**Source: investigator's manual Google Cloud Billing Console verification on December 1, 2026**, supplied privately in this chat. Eight **Google Developer Program Premium** promotional credits are available, each with **$10 remaining (100%)**, totaling **$80**. This supersedes the October 20 handoff's historical $60 balance. The separate old account balance is not pooled. These are investigator-confirmed console observations, not an independently retrieved CLI credit balance; no account switch or extra permission was attempted.

| Expiration | Available amount | $10 grants |
|---|---:|---:|
| May 21, 2027 | $10 | 1 |
| June 21, 2027 | $10 | 1 |
| July 21, 2027 | $20 | 2 |
| August 21, 2027 | $10 | 1 |
| September 21, 2027 | $10 | 1 |
| October 21, 2027 | $10 | 1 |
| November 21, 2027 | $10 | 1 |
| **Total** | **$80** | **8** |

Expanded rows display usage scope **“Following services: all of Google Cloud Platform and Google Maps APIs.”** Credit application type is **List pricing**. No service exclusions are displayed in those rows. This confirms the displayed broad scope; it does **not** establish specific G2/L4 or ancillary SKU eligibility or actual billing offsets. No net-cost reduction is assumed in the gross estimates below.

The current [developer-benefits FAQ](https://developers.google.com/profile/help/benefits) describes $10/month for AI Pro, one-year monthly-credit expiry and eligible Cloud products. Its [discount exclusions](https://cloud.google.com/skus/exclusions) explicitly include certain specialized GPU/VM offerings without resolving this account's G2/L4 eligibility. A GenAI-only credit is not evidence of Compute Engine coverage. Public terms cannot certify a particular grant's remaining value or application to a bill.

**Still unresolved:** specific eligibility and actual offsets for G2 CPU/RAM/L4, boot disks, IPv4 and network charges; account-wide accrued/pending charges and competing linked-project consumption in **Reports/Cost table**; and existing **Budgets & alerts** amounts, scope, credit treatment and actual/forecast thresholds. The investigator explicitly reports account-wide charges and budget alerts as pending manual verification. Obtain redacted confirmation and, if necessary, provider clarification of SKU coverage before a credit-funded proposal. Backend qualification is a separate blocker below. Zero out-of-pocket cost is not established by the $80 balance or the absence of displayed exclusions.

## Current price and conservative gross scenario

Official public prices checked December 1, 2026; **Iowa/us-central1, USD, Linux on-demand**, without promotional offsets, commitments, Spot assumptions or free-tier deductions:

| Component | Published price / planning assumption |
|---|---|
| `g2-standard-8` | **$0.853624312/hour**, includes 8 vCPUs, 32 GiB RAM and one L4; do not add a second GPU fee. [Official accelerator pricing](https://cloud.google.com/products/compute/pricing/accelerator-optimized). |
| Boot/artifact disk | Zonal `pd-balanced`: **$0.000136986/GiB-hour** (about $0.10/GiB-month). Plan one **100-GiB** disk for OS, archive, restored runtime, checkpoint and scratch. [Disk pricing](https://cloud.google.com/compute/disks-image-pricing). |
| External IPv4 | Standard VM in-use address **$0.005/hour**. Avoid retaining a reserved address; detached/residual resources need separate audit. [Network pricing](https://cloud.google.com/vpc/network-pricing). |
| Transfers | Internet ingress free at the network layer; budget up to **1 GiB outbound to North America at $0.12/GiB** without assuming free allowance. Destination/route changes require a new estimate. No NAT, load balancer, premium OS, vWS, bucket or snapshot is proposed. |

Planning envelope only: **30 minutes setup/artifact verification + 5 minutes qualification + 15 minutes frozen screen + 10 minutes evidence/cleanup = 60 minutes**. These are admission targets, not measured L4 timings or authorization for either stage. Charge the entire VM lifetime, including restore, idle and cleanup. Conservatively allow the 100-GiB disk to persist **24 hours** and 1 GiB egress: `0.853624312 + 100×24×0.000136986 + 0.005 + 0.12 = $1.307391`, approximately **$1.31 pre-tax**. A **two-hour VM/IP sensitivity** with the same disk/egress is **$2.166015**, approximately **$2.17 pre-tax**; it does not authorize an overrun. Every additional disk-retention day adds about **$0.329**.

Taxes, account-specific fees, actual route/transfer volume, residual resources and billing-report latency are unverified. A future proposal should request an explicit **gross-dollar authorization** (illustratively $3 only if confirmed taxes/fees fit), with no reliance on credit offsets, and stop if the forecast exceeds it. This estimate is not a spending cap. The smaller `g2-standard-4` is advertised at $0.706832276/hour with the same GPU but 16 GiB host RAM; retain the historical `g2-standard-8` candidate to avoid introducing a host-memory fit change merely to save about $0.147/hour. No machine was selected or allocated.

## Smallest portability changes, for later review only

Review basis: [Issue #57](https://github.com/mbzuaiciao/rl-reasoning-lab/issues/57), [CPU provenance](qwen3_cpu_staging_report.md), [sampling correction / PR #62](qwen3_sampling_correction.md), [actual-library qualification / PR #65](qwen3_library_qualification.md), [prepared payload / PR #69](qwen3_corrected_submission_preparation.md), [prior operational stop / PR #72](qwen3_corrected_screen_results.md), and [active authorization #78](https://github.com/mbzuaiciao/rl-reasoning-lab/issues/78). No active RLVR files, monitor or session were touched.

Reuse the [existing runner](../experiments/qwen3_baseline_readiness/run.py), artifact manifests, scorer and compact receipts. Qualified T4 runner SHA-256 is `fea1d359f709b089258ee1602b9b1dad6a1163c86dc508e8b7fd351192720f5e`; corrected payload is `21f779c7541d8efa345119e7e8ca900ea88bf7df78381ff455a81ec06b5a416d`. An L4 operational adaptation necessarily gets a **new reviewed source hash**; do not claim it is the unchanged qualified executable or reuse the old authorization.

| Boundary | Minimum future change / unresolved qualification |
|---|---|
| Artifacts | Reuse `Qwen/Qwen3-4B-Instruct-2507@cdbee75f17c01a7cc42f958dc650907174af0554`, all three shards (8,044,982,000 bytes) and the exact staged tokenizer/config/index manifest. Existing large artifacts are on Kaggle, not an identified GCP disk. A later explicitly approved transfer/access plan is required; no download now. Mirror tokenizer metadata differs: retain the pinned replacement. Rehash every byte before model construction. |
| Runtime | Reuse archive SHA-256 `d3751604772259d1419065574843f3291d7c4b3bc879621de394789d1eeec8d9`: Python 3.11.14, Torch 2.8.0/CUDA 12.8, Transformers 4.56.2, NumPy 2.2.6, SciPy 1.16.3. It was validated at **`/kaggle/working/probe-runtime`**, not arbitrary paths. Prefer preserving that prefix on Linux x86-64; qualify glibc/shared libraries, executable paths, imports and restored hashes before considering a rebuild. No package resolver or new container framework. |
| Hardware/driver | Current runner requires capability **7.5** and the bootstrap requires exactly **two T4s**; L4 is **8.9**, 24-GB GPU memory. Future explicit single-L4 admission must check one physical/visible card, correct name/capability and one-process execution. Current [Google driver guidance](https://docs.cloud.google.com/compute/docs/gpus/install-drivers-gpu) recommends R580 or later; [NVIDIA compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html) supports older CUDA applications on newer drivers. Verify the frozen CUDA 12.8 build and SDPA kernels rather than upgrading Torch/CUDA to match the host toolkit recommendation. [L4 specifications](https://docs.cloud.google.com/compute/docs/accelerator-optimized-machines), [capability](https://developer.nvidia.com/cuda/gpus). |
| Operational guards | Adapt only admission/card count/capability, bootstrap input paths, one-card NVML arrays, wall-time/accounting and provider status/release checks. Existing `free_only`, Kaggle paid-scaling, 3,000s native timeout/3,300s cancellation and two-card arithmetic cannot certify a GCP budget. Retain approval-first checks, fresh telemetry (≤5s), **12.5-GiB** sampled/allocator guard initially, artifact hashes, offline loading, deadline/forecast stops and fresh output directories. Never falsify Kaggle flags to pass admission. |
| Scientific behavior | Keep FP16/SDPA; 16 development-only prompts × four responses, fixed order/grouping and seed 57001 once; native template/EOS; do_sample=true, temperature/top-p=1/1, top-k=0, min-p disabled, repetition penalty 1, cache enabled, 192-token cap; verifier v1.0.0/references; F≥58/64, truncations≤3/64, D/E=13–57/64 and 7–57/64 respectively, ≥4 mixed groups/16. Preserve impossibility stops and observed/planned denominators. No tools, repairs, resampling, pooling or training. |

The roughly 7.49-GiB FP16 parameter payload plus prior 0.668-GiB four-row KV estimate makes 24-GB hardware plausible; activation/workspace/allocator usage, host-RAM peak, speed and numerical stability remain unmeasured. Additional GPU memory does not justify weakening the existing memory guard. SDPA can choose different kernels on Ada; identical seeds need not give identical responses across hardware. This is a backend/runtime qualification, not a scientific treatment or a controlled RL comparison.

A later separately authorized **weight-free** phase should first verify archive restoration, exact package/source identities, tokenizer/rendered hashes, actual-library sampling merge and one-card telemetry/deadline rejection paths. A separately approved **bounded GPU smoke**, if needed, should attest driver/CUDA/FP16/SDPA compatibility, finite outputs, effective sampling, peak memory and timing under the same prompt/token/batch constraints, preserving raw evidence separately. Smoke responses never fill screen slots; the fresh screen retains its original protocol. Neither check runs in this PR; no substitutions or automatic retries.

## Future controls and decision

Before any execution proposal: resolve SKU eligibility/actual credit offsets, account-wide charges and budget alerts; identify authorized artifact access and a compatible OS/driver; review the small operational diff and fresh qualification identity; and recheck shared allowance/quota/conflicts. The available credit amount, expirations and displayed scope are now investigator-confirmed and need not be re-requested for this snapshot. Preserve sufficient included Codex allowance for RLVR monitoring, cancellation, confirmed release and reporting; the recharge is investigator-reported, not an independently metered reservation. This assessment performs no parallel experiment or paid Codex purchase.

For a later explicitly authorized VM only, combine an early cooperative deadline with a provider-enforced [maximum runtime or termination timestamp](https://docs.cloud.google.com/compute/docs/instances/limit-vm-runtime), explicit STOP/DELETE action and an independent attended CLI shutdown fallback. Verify applicability and permissions in the proposal; no scheduler/controller is built here. Stop early enough to preserve evidence before termination. [Budget alerts](https://docs.cloud.google.com/billing/docs/how-to/budgets) are notifications, not hard caps; no Compute Engine spend cap is established here. Neither timeout nor billing telemetry guarantees an exact gross-cost ceiling.

Preserve compact raw outputs, hashes, package/driver metadata, timestamps and cost assumptions privately with a redacted research summary. After a later run, require provider operation completion and confirmed TERMINATED/deleted VM, then inventory/delete only specifically authorized disposable disks/IPs after evidence preservation. Check residual disk/IP/snapshot/storage charges and follow up after billing settles; a cancellation request or stopped VM alone is insufficient cleanup evidence.

**Minimal next step:** investigator reviews this updated memo and supplies the remaining redacted account-wide charge/budget evidence and SKU-coverage clarification. Keep L4 qualification **BLOCKED** pending those findings and a narrowly reviewed portability/qualification proposal. No automatic cloud fallback follows either a Kaggle result or a future GO. No Fisher-R1 work or shared frontend/status files are changed. Stop for investigator review without merging.

Validation: all six relative links resolve; private handoff identifiers are absent; the retained runner hash and both cost calculations match; whitespace checks pass. This is a one-file documentation change, so no model imports, experiment tests or dependency changes were needed.

Credit-update validation: seven expiration rows sum to eight $10 grants / $80 and match the supplied manual confirmation; redaction and whitespace checks pass. Prior CLI, pricing and backend findings retain their original evidence dates and were not rechecked for this update.
