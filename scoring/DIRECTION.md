# Research Direction

## Research Problem
Improve learned primal heuristics for MILPs with both integer and continuous variables. The central question is how to generate complete mixed-variable assignments that are low-cost and feasible.

## Core Contribution
Work within the family of learned mixed-variable solution generators. Improvements should address how integer and continuous variables are modeled, coupled, refined, or guided during generation.

## Approach Scope
Methods may change the graph encoder, denoising model, mixed-variable path, guidance objective, sampling schedule, training curriculum, or postprocessing projection, as long as they remain learned primal heuristics for the same mixed-variable MILP task.

## Out of Bounds
- Replacing the benchmark with a different optimization problem.
- Reporting exact-solver solutions as the method output.
- Ignoring continuous variables and reconstructing them with a separate exact optimizer at evaluation time.
- Changing the evaluator so infeasible assignments are not penalized.
