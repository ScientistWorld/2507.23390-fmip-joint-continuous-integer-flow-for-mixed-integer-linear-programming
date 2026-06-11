# Evaluation Targets

## Primary: fixed_charge_core
Tests whether a learned heuristic can produce high-quality complete solutions on a mixed binary-continuous MILP benchmark.
- **Metrics**: `mean_relative_gap`, `median_relative_gap`, and `tail_relative_gap_q90` (lower is better), plus `near_optimal_rate` (higher is better). These are scale-compatible analogues of the paper's GAP column for the synthetic fixed-charge benchmark.
- **How to run**: `bash scripts/reproduce.sh`, then inspect `scoring/scores.json`.

## Constraint: fixed_charge_core
Tests whether low objective gap is achieved without violating the MILP constraints.
- **Metrics**: `mean_constraint_violation` (lower is better), `feasible_rate` (higher is better)
- **How to run**: `bash scripts/evaluate.sh` after prediction artifacts exist.

## Robustness: fixed_charge_core
Tests whether gains come from solving the complete mixed-variable assignment problem rather than only a simpler subproblem.
- **Metric**: `mean_relative_gap` (lower is better), interpreted together with feasibility metrics.
- **How to run**: `bash scripts/evaluate.sh` after prediction artifacts exist.
