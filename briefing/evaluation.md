# Evaluation

## Metrics

- **Objective value**: the MILP objective of the predicted complete assignment.
- **Primal gap**: absolute difference between the penalized predicted objective and the best known objective. Lower is better.
- **Relative gap**: primal gap divided by `|best_known| + 1`. Lower is better.
- **Constraint violation**: total violation of demand, capacity-coupling, bound, and integrality constraints. Lower is better.
- **Feasible rate**: fraction of instances with violation at most `1e-5`. Higher is better.

## Baselines and Targets

The paper reports that the proposed learning heuristic lowers primal gaps against supervised and generative baselines, with its IP ablation showing lower gap for the full system than variants without guidance or without continuous-variable modeling. This reproduction uses a scaled fixed-charge MILP benchmark where the same success pattern is expected: the full learned heuristic should beat a greedy feasible baseline, an integer-only learned variant, and an unguided variant while maintaining feasibility.

## Evaluation Protocol

Run `scripts/reproduce.sh` to generate the fixed train/validation/test split, train all reproduced methods, produce prediction artifacts in `outputs/`, and write `scoring/scores.json`. The evaluator only reads prediction artifacts and `data/fixed_charge_instances.jsonl`; it does not import from `method/`.
