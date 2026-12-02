# Overview

- **Paper ID:** 2507.23390
- **Title:** FMIP: Joint Continuous-Integer Flow for Mixed-Integer Linear Programming
- **Domain:** Optimization / Learning to Optimize
- **TL;DR:** FMIP learns a flow over complete mixed integer-continuous MILP solutions and steers sampling with the objective and constraint violations, to produce better primal heuristics.

## Short Summary

The paper studies learned primal heuristics for MILPs, where good solutions require coordinated integer and continuous choices. Earlier generative heuristics modelled only the integer variables. FMIP instead trains a graph flow-matching model that denoises both variable types jointly. At inference it guides the trajectory with instance-specific objective and constraint feedback. The paper reports lower primal gaps than SL, DIFUSCO and IP-Guided-Diff on eight benchmarks under four downstream solvers.

## This Gym

The paper's eight benchmarks and commercial-solver pipeline are replaced by a scaled substitute:

- **Problem.** A synthetic multi-commodity fixed-charge supply MILP with 60 binary and 60 continuous variables and 68 rows.
- **Downstream step.** A fixed Neural-Diving-style completion: integers are fixed and the continuous part is solved exactly by LP.
- **Test.** 200 hidden test instances, scored under a CPU budget with MILP/LP solvers unavailable to the method.

## Key Paper Results

- Average relative primal-gap improvement over the best learning baseline: 41.34%.
- IP ablation, absolute GAP with Predict-and-Search:

  | variant | GAP |
  |---|---|
  | full FMIP | 0.18 |
  | without guidance | 0.24 |
  | without continuous variables | 0.54 |
