# Reproduction Milestones

**Current: method_runs**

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

## Stop Justification
- Not stopped. Current milestone is `method_runs`; core-claim reproduction still requires the repaired full FMIP run to beat baselines while maintaining feasibility.
