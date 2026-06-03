# Problem Definition

## Research Question

Can a learned heuristic produce high-quality complete assignments for mixed-integer linear programs, including both discrete and continuous decision variables, so that a solver or evaluator can quickly obtain low-gap feasible primal solutions?

## Why It Matters

MILPs are central to scheduling, allocation, network design, and supply-chain planning, but exact solution can be slow. Better primal heuristics can reduce search effort and provide useful feasible decisions under tight time budgets.

## Success Criteria

A successful system returns complete mixed-variable assignments with low objective gap to the best known solution, low or zero constraint violation, and useful performance beyond simple heuristics that ignore the coupling between binary and continuous variables.
