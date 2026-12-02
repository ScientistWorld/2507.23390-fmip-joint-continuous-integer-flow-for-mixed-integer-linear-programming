# Research Direction

## Research Problem
Improve learned primal heuristics for MILPs whose integer decisions are coupled to continuous decisions. The question is how to generate, for an unseen instance and within a small compute budget, integer assignments whose best continuous completion is close to optimal and always feasible.

## Core Contribution
Work within the family of learned solution generators. Improvements may address:
- how integer and continuous variables are represented and modelled jointly;
- how they are coupled during generation;
- how instance-specific objective and feasibility information steers generation;
- how the generator is trained;
- how a final assignment is selected among the generator's own candidates.

## Approach Scope
In scope:
- the graph representation and backbone;
- the generative process (paths, schedules, number of steps);
- guidance (targets, weights, temperatures, balancing);
- training objectives and curricula;
- sampling several candidates from the learned model and choosing among them with the model's own estimates.

All of this must fit the CPU budget.

## Out of Bounds
- Exact or LP-based solving at prediction time: MILP solvers, LP relaxations, LP-evaluated local search, or re-implementations of these.
- Hand-written combinatorial search that replaces the learned model.
- Training on more labelled instances than provided, or on the evaluation instances.
- Changing the evaluator, the downstream completion step or the problem definition.
