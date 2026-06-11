# Experiment Overview

## fixed_charge_core
Measures whether a learned primal heuristic can solve a fixed-charge resource allocation MILP with coupled binary activation and continuous allocation decisions. The experiment checks both solution quality and feasibility, and compares against simpler reference systems to verify that the benchmark rewards complete mixed-variable assignments.

## deterministic split scoring
Reports the same fixed-charge metrics on two deterministic halves of the test split. This checks that improvements are not concentrated in one subset and gives future agents a visible/held-out diagnostic surface while preserving the same prediction artifact format.
