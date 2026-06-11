# Evaluation

## Metrics

- **Objective value**: the MILP objective of the predicted complete assignment.
- **Primal gap**: absolute difference between the penalized predicted objective and the best known objective. Lower is better.
- **Relative gap**: primal gap divided by `|best_known| + 1`. Lower is better.
- **Constraint violation**: total violation of demand, capacity-coupling, bound, and integrality constraints. Lower is better.
- **Feasible rate**: fraction of instances with violation at most `1e-5`. Higher is better.

## Baselines and Targets

This reproduction uses a scaled fixed-charge MILP benchmark. The target pattern is that a strong learned primal heuristic should reduce normalized optimality gaps relative to simple feasible and partial-modeling baselines while maintaining feasibility.

## Evaluation Protocol

Run `scripts/reproduce.sh` to generate the fixed train/validation/test split, train the packaged methods, produce prediction artifacts in `outputs/`, and write `scoring/scores.json`. A future method can be evaluated by writing the same JSONL prediction format and running `scripts/evaluate.sh`; the evaluator only reads prediction artifacts and `data/fixed_charge_instances.jsonl`.
