# Problem Definition

## Research Question

Can a learned heuristic produce high-quality assignments for mixed-integer linear programs (MILPs) whose binary decisions are tightly coupled to continuous decisions, so that a fixed downstream step obtains low-gap feasible primal solutions on instances the heuristic has never seen?

## The Benchmark Family

Multi-commodity fixed-charge supply. Each instance has 60 facilities and 8 commodities:

- Facility `i` may be opened (binary `y_i`, fixed cost `f_i`). An open facility runs at a continuous level `0 <= x_i <= cap_i` (unit cost `c_i`). A closed facility must run at level 0.
- Running facility `i` at level `x_i` supplies `yields[i, k] * x_i` units of every commodity `k` it produces. Each facility produces 2-3 commodities.
- Every commodity demand `D_k` must be covered.
- The goal is to minimise `sum_i f_i y_i + c_i x_i`.

As a generic MILP:

    min   w^T [y; x]
    s.t.  sum_i yields[i, k] x_i >= D_k        (covering rows)
          x_i - cap_i y_i        <= 0          (coupling rows)
          y in {0,1}^60,  0 <= x <= cap

Every instance comes in two forms:

- `milp`: the generic tuple of objective, sparse `A`, row bounds, variable bounds and integrality.
- `params`: the problem-specific arrays.

The public generator, the training split (with optimal solutions) and the validation split (with best-known objectives) are in `data/fixed_charge_instances.jsonl`, written by `data/fixed_charge_milp.py`. Held-out test instances come from the same distribution but are not part of the workspace.

## Why It Matters

Fixed charges couple discrete opening decisions with continuous operating levels. Which set of facilities is cheapest depends on how they jointly cover every commodity. This coupling between integer and continuous variables is what makes MILPs in supply-chain, network-design and energy planning hard.

## Success Criteria

On unseen instances the method should:

- return integer assignments whose best continuous completion has a small relative primal gap to the best known objective;
- never return an assignment that cannot be completed feasibly;
- clearly beat simple heuristics, within the evaluator's per-instance compute budget.
