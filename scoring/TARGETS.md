# Evaluation Targets

All targets live in the single scored experiment `fixed_charge_core`. Numbers are from the hidden test (200 held-out instances); the visible split (`scripts/evaluate_train.sh`, 200 validation instances) gives comparable values.

## Primary: solution quality (`fixed_charge_core`)
Tests whether a learned generator produces integer assignments whose exact continuous completion is close to the best known objective on unseen instances.

- **Metrics** (all scored):
  - `mean_relative_gap` (primary, lower is better);
  - `median_relative_gap` and `tail_relative_gap_q90` (lower is better);
  - `near_optimal_rate` (gap at most 1%, higher is better).
- **Reference** (`fmip_full`): mean 0.0273, median 0.0207, q90 0.0587, near-optimal 0.245.
- **Headroom:** every gap metric is bounded below by 0, and the hidden-test optimum is known. Variants of the learned generator have reached about half the reference's mean gap within the CPU budget.
- **How to run:** `bash scripts/evaluate_train.sh` (visible split); the hidden test is `scripts/evaluate_test.sh`.

## Constraint: feasibility (`fixed_charge_core`)
Tests that low gap is not bought by returning assignments that cannot be completed. An infeasible, missing or invalid assignment counts as the worst gap (1.0) on that instance.

- **Metric:** `feasible_rate` (higher is better, scored).
- **Values:**
  - `fmip_full`: 1.0;
  - the generator's raw output before its coverage step (`fmip_no_repair`): 0.62;
  - a crashed, over-budget or NaN run: 0.0.

## Ablation / baseline pattern (same metrics)
Tests that the benchmark rewards the paper's ingredients. Mean relative gap per entry:

| entry | what it is | mean gap |
|---|---|---|
| `integer_only_flow` | integer-only generation | 0.0447 (clearly worse than `fmip_full`) |
| `sl_baseline` | one-shot supervised | 0.452 |
| `greedy_rule` | hand-written rule | 0.203 |
| `fmip_no_guidance` | guidance removed | 0.0248 |
| `fmip_no_feasibility_guidance` | feasibility guidance term removed | 0.0295 |
| `fmip_no_objective_guidance` | objective guidance term removed | 0.0268 |

The last three are within noise of `fmip_full`. The paper's guidance gain is **not** reproduced on this benchmark (see `HARDENING.md`).
