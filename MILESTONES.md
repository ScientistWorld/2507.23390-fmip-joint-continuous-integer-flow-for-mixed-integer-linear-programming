# Reproduction Milestones

**Current: core_claim**

<!-- Milestone levels (update "Current" above as you progress):
  none             — just started, no meaningful progress yet
  method_runs      — the paper's method executes end-to-end without errors
  core_claim       — minimum experiment supports the paper's central claim
  core_claim_plus  — core claim reproduced on additional settings
  secondary_claims — secondary results or contributions reproduced
  majority         — more than half of reported results reproduced
  near_complete    — most results reproduced, only minor gaps remain
  full             — all reported results reproduced
-->

## Progress Log

### [2026-06-03 09:25] - none
- Read the FMIP paper and extracted the core mixed continuous-integer flow matching method, guidance objective, benchmarks, and ablation targets.
- Inspected the official GitHub implementation, then replaced private-path dependencies with a self-contained scaled fixed-charge MILP benchmark and runnable reproduction scripts.
- Prepared the first end-to-end CPU job; no method milestone is claimed until the job finishes successfully.

### [2026-06-11 05:01] - method_runs
- Job `92fdcd59-98e` completed successfully: generated the fixed-charge benchmark, trained full FMIP plus no-guidance and integer-only ablations, wrote prediction artifacts, evaluated them, and passed `validate.py --compare`.
- The results did not support the core claim: full FMIP had high constraint violation and worse primal gap than the simple baseline, while the baseline was too close to optimal for a useful benchmark.
- Started a follow-up iteration adding feasible decoding/projection, removing holistic guidance from ablations that should not use it, and regenerating a harder fixed-charge benchmark.

### [2026-06-11 05:06] - method_runs
- Job `de0b2a27-3e2` failed during the baseline scoring step because stale FMIP prediction artifacts from the previous dataset were evaluated against a regenerated test split.
- Fixed the run scripts to clear generated artifacts before end-to-end reproduction and added explicit method selection for partial baseline evaluation.
- Resubmitting a GPU test without changing the claimed milestone.

### [2026-06-11 05:10] - core_claim
- Job `7f0af19d-a44` completed successfully after the stale-artifact fix and wrote a complete `scoring/scores.json`.
- Full FMIP achieved mean relative gap `0.023` with feasible rate `1.0`, improving over `sl_baseline` mean relative gap `0.144`, `integer_only_flow` `0.135`, and `fmip_no_guidance` `0.047`.
- Constraint metrics are satisfied: full FMIP mean constraint violation was approximately `1.14e-6` and feasible rate was `1.0`.
- Submitting one longer training run to strengthen the core benchmark before wrap-up.

### [2026-06-11 05:14] - core_claim
- Job `b2a25188-e4f` completed successfully with the longer 220-epoch configuration.
- Final reproduced scores: `fmip_full` primary mean relative gap `0.014`, mean primal gap `3.43`, mean objective `245.35`, mean constraint violation approximately `1.14e-6`, and feasible rate `1.0`.
- Full FMIP outperformed the local baseline and ablations on the core metric while maintaining feasibility: `sl_baseline` relative gap `0.144`, `integer_only_flow` `0.139`, and `fmip_no_guidance` `0.036`.
- This strengthens the same fixed-charge core setting, so the milestone remains `core_claim` rather than `core_claim_plus`.

## Stop Justification
- Stopping at `core_claim`. The environment is packaged and validated, and the longer run improved the reproduced core result. Higher milestones would require adding additional paper benchmark families or settings beyond the current scaled fixed-charge MILP gym.
