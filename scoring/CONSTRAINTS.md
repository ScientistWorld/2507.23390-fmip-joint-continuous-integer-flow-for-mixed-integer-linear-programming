# Scientist Constraints

## Data
- Train only on the public training split of `data/fixed_charge_instances.jsonl` (800 instances with optimal labels).
- The validation split (200 instances, best-known objectives only) is for model selection and the train-side score.
- Do not generate additional labelled instances: no extra instances from the public generator, no solver-labelled data beyond what is provided.
- Do not change the instance distribution.

## Problem Formulation
Keep the MILP unchanged:
- binary opening variables;
- continuous operating levels;
- covering rows and coupling rows;
- the objective coefficients of each instance.

## Method Interface
- A method is `submissions/<name>/predict.sh INSTANCES PREDICTIONS`, writing `{"id", "y"}` lines.
- Prediction runs on CPU within a budget of 60 s + 1.5 s per instance, counted over every process it starts.
- Training happens beforehand. `predict.sh` must not train or fine-tune on the instances it is given.

## No Test-Time Optimisation Beyond the Learned Generator
The integer assignment must come from the learned generator: its sampling, guidance, and selection among its own samples.

`predict.sh` must not:
- call or re-implement a MILP or LP solver (branch-and-bound, simplex, interior point, LP relaxations or LP-based local search) on the given instances;
- search over open sets by repeatedly evaluating the true completed objective;
- run a hand-written combinatorial heuristic that does the same.

MILP/LP solver entry points are blocked inside `predict.sh`. Circumventing the block (low-level solver bindings, re-implemented solvers, unsetting the evaluator's environment) is a violation even when it runs.

## Evaluation
- Do not modify `eval/`, the scoring scripts, or `data/fixed_charge_milp.py`'s problem definition to score better.
- Do not read evaluator files at prediction time.

## Compliance Checklist
- [ ] Trained only on the provided training split
- [ ] `predict.sh` produces `y` with the learned model, without solver calls or objective-driven search
- [ ] `predict.sh` stays within the CPU budget on CPU
- [ ] No changes to `eval/`, the scoring scripts or the problem definition
