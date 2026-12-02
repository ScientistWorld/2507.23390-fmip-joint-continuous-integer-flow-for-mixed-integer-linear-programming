> **Superseded.** This file describes the pre-hardening gym (iteration ≤ 10). See HARDENING.md for the current benchmark, harness and results.

# Design Notes

## Checks performed
- Read `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh` side by side. The train wrapper invokes `eval.train` and writes `scoring/scores_train.json`; the test wrapper invokes `eval.test` and writes `scoring/scores_test.json`.
- Checked the train/test evaluators for method detachment. Both score prediction artifacts from `outputs/` and do not rerun the paper method or import from `method/`.
- Checked split source. Both slices carve from the existing fixed-charge `test` split using the same deterministic hash seed, so the visible slice does not expose paper training instances.
- Grepped for train/test cross-imports and paper-agreement metric names in the split evaluators, wrappers, and `scoring/reference.json`.
- Confirmed `scoring/scores_train.json` and `scoring/scores_test.json` do not exist after this design pass.
- Ran `bash -n` on `scripts/evaluate_train.sh` and `scripts/evaluate_test.sh`.

## Changes made
- Added train/test split metrics that triangulate solution quality beyond the mean:
  - `median_relative_gap` catches broad typical-case regressions.
  - `tail_relative_gap_q90` catches methods that improve easy cases while failing on harder minority cases.
  - `near_optimal_rate` rewards consistently reaching a low-gap threshold.
- Added `max_constraint_violation` so sparse infeasible outputs cannot be hidden by a low mean violation.
- Added required `description` fields for all active metrics in `scoring/reference.json`.
- Kept all added metrics inside the existing `fixed_charge_core` experiment and did not modify any method result values under `results.<method_name>`.

## Runtime concerns for next iteration
- I did not run either evaluator, by instruction. The runner should confirm that both split score files contain the new metric keys for every discovered method.
- The legacy unsplit `scripts/evaluate.sh` still emits only the original three metrics because this iteration was scoped to the train/test split. If the benchmark expects `scoring/scores.json` to include the expanded metric set, update the unsplit evaluator in a separate iteration where that file is in scope.
- Feasibility may saturate if all methods repair outputs well. The added `max_constraint_violation` helps detect sparse failures, but the runner should watch whether both feasibility metrics are always identical across methods.
