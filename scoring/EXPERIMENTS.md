# Experiment Overview

## fixed_charge_core
Measures how well a learned heuristic solves unseen mixed binary-continuous MILPs from one family: multi-commodity fixed-charge supply, with 60 facilities and 8 commodities. The binary opening decisions are coupled to continuous operating levels.

For each held-out instance the method proposes which facilities to open. A fixed downstream step, shared by every method, completes the continuous decisions exactly. The experiment then records:
- how far the completed solution's cost is from the best known solution (mean, median, 90th percentile, and the share within 1%);
- whether the proposal could be completed feasibly at all.

Proposals are produced under a per-instance CPU budget without access to exact solvers. The experiment therefore measures the quality of the learned heuristic itself, not the amount of search spent on each instance.

Simple reference systems anchor the scale:
- a hand-written rule;
- a one-shot predictor;
- a generator that ignores the continuous variables.

A method must clearly beat these, and must stay feasible, to score well.
