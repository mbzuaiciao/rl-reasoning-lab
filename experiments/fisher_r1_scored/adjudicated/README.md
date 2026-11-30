# Authorized unblinded offline analysis

The investigator authorized this stage on November 30, 2026. `authorization.json` records that instruction and the pre-key lock/coverage checks. The frozen dataset, contract, original review and all case-level approvals are unchanged. The original judgment lock remains at `../review/case-adjudication-2026-11-30/locked/`.

- `analysis.json`: all six model-specific axis distributions, frozen-contract primary/secondary counts, supplementary logical outer bounds, motif contrasts and endpoint-bootstrap variability.
- `unblinded-records.jsonl`: all 192 reviewed responses joined to model/task/instance/variant, with original unknowns, exceptions, approval provenance and both outcome types preserved.
- `evidence-manifest.json`: hashes for this analysis and the publication files, with original release and review-lock provenance.

Run `python -m experiments.fisher_r1_scored.adjudicated_analysis` using NumPy. The script first checks all judgment-lock files, actual 127-case coverage, the fixed 105+22 sets and frozen bank/contract hashes. It then reads the locally excluded key, or reuses the mapping in the published joined records if that key is unavailable. It does not execute any response code or statistical reference procedure. The private key is not published.

The full-bank primary remains unavailable: 51 substantive adjudications are pending. Contract pending outcomes stay `null` even where a known negative axis would logically preclude success. Supplementary bounds tighten those cases to [0,0] without changing their contract disposition; other pending cases retain [0,1]. These are conservative marginal outer bounds, not a completed primary result, sharp bounds under shared family rulings, or imputed scores.

Identification ranges describe unresolved outcome assignments on this finite task bank. Separate bootstrap endpoint percentiles describe resampling variability of those range endpoints, preserving both models/all variants inside each instance and sampling eight instances within each fixed motif (10,000 resamples, PCG64 seed260807438). They are not jointly calibrated confidence regions or evidence of universal transfer/specialization.

Historical manifests remain immutable release snapshots. For files subsequently appended or updated (such as the scored report and frontend), verify the original release against git commit `28067528e2e2d1d6a760328cae5d0fd79c52727e`; the new evidence manifest covers current publication bytes. Nothing in those historical snapshots is retroactively represented as human approval.

Validation: 27 focused analysis/contract/packaging Python tests; 11 frontend tests; Astro check with zero errors/warnings/hints; production build and generated synthesis/results routes. No model downloads, inference, GPU execution, training, new statistical verification, criteria changes or new experiments.
