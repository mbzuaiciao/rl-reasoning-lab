# Completed FP16 feasibility evidence

All eight authorized unscored trajectories are complete. These files preserve the actual submitted sources and receipts; **do not resubmit them or execute additional model calls without new authorization**. No scored-bank execution or human statistical approval is recorded.

Read [the report](../../../docs/fisher_r1_fp16_operational_report.md) and [summary.json](summary.json). `probe.py` and `backend/` record two environment/backend GPU probes; `staging/` and `runtime-inputs/` record CPU-only preparation; `smoke/` records the single offline model session. Private Kaggle outputs retain both pinned checkpoints and wheels; no tensor binaries are in Git.

`smoke/trajectory-records.json` retains all assistant outputs, executed R code/stdout, usage, timing and parsing results. The original `smoke/smoke-receipt.json`, including repeated rendered prompts, remains unchanged locally and in the private Kaggle notebook named in `summary.json`; it is intentionally excluded from Git. Its SHA-256 is pinned in the summary and evidence manifest. No logs or downloaded artifacts were deleted when preparing the compact review copy.

`python3 experiments/fisher_r1_feasibility/fp16/summarize.py` reads that already-saved raw receipt and recomputes the review summary without network, models or job submissions. A fresh clone needs the original private receipt supplied separately; the script does not fetch it. Do not rerun CPU staging or GPU execution merely to reproduce the arithmetic.

`freeze.json` hashes the retained review artifacts, submitted sources, authorization and report. It excludes itself and the privately retained raw receipt (pinned separately). This operational manifest does not replace or modify either the original task-bank freeze or evaluation contract v2.0.0.

Recorded CSVs retain their original CRLF bytes, and raw logs retain emitted whitespace. These are evidence, not files to reformat. Whitespace validation treats CRLF as a line ending and excludes raw `.log` files; submitted-source and evidence hashes validate their exact bytes separately.
