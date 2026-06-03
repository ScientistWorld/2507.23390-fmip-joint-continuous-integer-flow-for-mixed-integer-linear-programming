# Overview

- **Paper ID:** 2507.23390
- **Title:** FMIP: Joint Continuous-Integer Flow for Mixed-Integer Linear Programming
- **Domain:** Optimization / Learning to Optimize
- **TL;DR:** FMIP learns a mixed-variable flow over complete MILP solutions and uses objective/constraint guidance to produce better primal heuristics.

## Short Summary

The paper studies learned primal heuristics for MILPs, where good solutions require coordinated choices over both integer and continuous variables. Prior generative heuristics mainly modeled integer variables, limiting their ability to use full objective and feasibility feedback. FMIP trains a graph-based flow-matching model to denoise both variable types jointly, then guides the sampling trajectory with instance-specific MILP objective and constraint violations. The paper reports lower primal gaps across eight MILP benchmarks and stronger ablation results when continuous modeling and guidance are retained.

## Key Results

- Average relative primal-gap improvement over the best learning baseline: 41.34%.
- IP ablation: full FMIP with Predict-and-Search reports GAP 0.18 versus 0.24 without guidance and 0.54 without continuous-variable modeling.
- FMIP remains compatible with several solver wrappers and graph backbones in the paper's experiments.
