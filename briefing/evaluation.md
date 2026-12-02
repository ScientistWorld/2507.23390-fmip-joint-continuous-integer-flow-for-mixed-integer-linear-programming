# Evaluation

## Method Interface

A method is a directory `submissions/<name>/` containing an executable `predict.sh`. The evaluators call it as

    bash submissions/<name>/predict.sh INSTANCES.jsonl PREDICTIONS.jsonl

**Input.** One JSON object per line, with these fields:
- `id`
- `milp`: the generic MILP tuple
- `params`: the problem-specific arrays

**Output.** One JSON object per line:

    {"id": "<id>", "y": [0 or 1 for each of the 60 facilities]}

Anything else in the output is ignored.

**Execution rules.**
- The script runs from the workspace root, on CPU only.
- It has a CPU-time budget of **60 s + 1.5 s per instance**, summed over every process it starts. Exceeding the budget fails the run.
- MILP and LP solver entry points are unavailable while it runs (scipy's `milp`/`linprog`, HiGHS, and other solver packages).
- It must not train on the instances it is given.

## Fixed Downstream Step and Scoring

1. **Completion.** For every instance the evaluator takes the submitted open set `y` and solves the continuous part exactly with an LP: the cheapest levels `x` that cover every demand using only open facilities. This step is the same for every method.
2. **Per-instance gap.** The gap is `(objective - best_known) / (|best_known| + 1)`, clipped to [0, 1].
3. **Failed instances.** An instance scores gap 1.0 and counts as infeasible if its `y` is:
   - missing,
   - of the wrong length,
   - non-finite or not binary (tolerance 1e-6),
   - or unable to cover every demand even with all open facilities at full capacity.
4. **Failed runs.** A run that crashes, exceeds the budget or writes no file gets the worst value in every metric.

| metric | direction | meaning |
|---|---|---|
| `mean_relative_gap` (primary) | lower | mean per-instance gap |
| `median_relative_gap` | lower | median per-instance gap |
| `tail_relative_gap_q90` | lower | 90th-percentile gap |
| `near_optimal_rate` | higher | fraction of instances with gap at most 1% |
| `feasible_rate` | higher | fraction of instances with a valid, completable assignment |

The evaluator computes every number itself from `y` and the instance data; nothing the method reports is trusted.

## Train-Side and Hidden Evaluation

- **Train side.** `bash scripts/evaluate_train.sh` (no arguments) scores every `submissions/*/predict.sh` on disk against the public validation split (200 instances). It writes `scoring/scores_train.json`.
- **Hidden test.** After you finish, the hidden test runs the same interface, budget and scoring on 200 held-out instances from the same distribution. It writes `scoring/scores_test.json`.

## Reference Points (hidden test, mean relative gap)

- A hand-written greedy rule (`baseline/`) scores about 0.20.
- A one-shot supervised GNN scores about 0.45.
- The reference learned generator, and the best result reached so far, are given in `scoring/TARGETS.md`.
