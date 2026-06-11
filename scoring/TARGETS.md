# Evaluation Targets

## Primary: fixed_charge_core
Tests whether a learned heuristic can produce high-quality complete solutions on a mixed binary-continuous MILP benchmark.
- **Metric**: `mean_relative_gap` (lower is better). This is the scale-compatible analogue of the paper's GAP column for the synthetic fixed-charge benchmark.
- **How to run**: `bash scripts/reproduce.sh`, then inspect `scoring/scores.json`.

## Constraint: fixed_charge_core
Tests whether low objective gap is achieved without violating the MILP constraints.
- **Metrics**: `mean_constraint_violation` (lower is better), `feasible_rate` (higher is better)
- **How to run**: `bash scripts/evaluate.sh` after prediction artifacts exist.

## Ablation: fixed_charge_core
Tests whether the full system improves over variants that remove guidance or continuous-variable modeling. The local greedy method is scored as `sl_baseline`, a scaled proxy for the paper's supervised baseline slot.
- **Metric**: `mean_relative_gap` (lower is better)
- **How to run**: `bash scripts/method.sh` trains and writes all ablation prediction artifacts.
