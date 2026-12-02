> **Superseded.** This file describes the pre-hardening gym (iteration ≤ 10). See HARDENING.md for the current benchmark, harness and results.

# Verification Report

## Initial Assessment

The workspace entered final verification at `core_claim_plus`. The claimed milestone remains justified for the packaged scope: a scaled fixed-charge mixed-integer benchmark with artifact-based scoring where the reproduced method improves normalized optimality gap over the included baselines while preserving feasibility.

I checked the folder layout, method/problem separation, scoring contract, train/test split artifacts, and reusable scripts. The workspace already had a valid self-contained synthetic dataset in `data/`, no required external downloads, and evaluators that read prediction artifacts rather than calling into `method/`.

## Issues Found

- **Minor**: generated `trajectory/turn_*_raw.jsonl` logs, job logs, and example harness snippets were still tracked even though they are system/runtime artifacts rather than reusable gym deliverables.
- **Cosmetic**: `README.md` and `manifest.json` are runtime-mounted character devices in this environment and cannot be unlinked from the live workspace, but the tracked repository versions remain ordinary files. This is not a gym blocker.
- **None critical**: I found no method leakage in the strict method-agnostic documents, no `eval/` dependency on `method/`, no `shared/` references in committed code paths, no wall-clock scoring metric, and no metric that optimizes deviation from published paper values.

## Fixes Applied

- Removed generated trajectory logs, job logs, and example harness snippets from version control, and added ignore rules for future `jobs/` and `examples/` artifacts.
- Re-ran `bash scripts/evaluate.sh`, `bash scripts/evaluate_train.sh`, and `bash scripts/evaluate_test.sh`; all completed successfully.
- Re-ran `python validate.py --compare`; validation passed and the reproduced scores remain numerically plausible for the scaled benchmark.
- Rechecked that train/test evaluation uses separate evaluator paths, writes separate score files, carries slice metadata, and scores the same four method keys on both slices.
- Confirmed `scripts/download.sh` is intentionally self-contained with no network URLs because all benchmark data is deterministic and tracked under `data/`.

## Final Judgment

The workspace is ready to serve as a research gym. Improve-mode agents can inspect the reproduced method and existing outputs, while from-scratch agents can use the problem definition, tracked data, constraints, and artifact-based evaluator without importing or depending on `method/`.

- Milestone: core_claim_plus
- Ready for gym use: yes
- Confidence: high
- Key limitation: scaled synthetic fixed-charge MILP benchmark only
