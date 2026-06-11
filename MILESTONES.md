# Reproduction Milestones

**Current: method_runs**

## Progress Log

### [2026-06-11 05:18] - method_runs
- Implemented a scaled FMIP reproduction for fixed-charge MILP with joint integer/continuous flow matching over a typed MILP graph.
- Trained the method and ablation variants end-to-end on generated MILP instances and produced prediction artifacts for evaluation.

### [2026-06-11 05:54] - core_claim
- Job `b2a25188-e4f` completed successfully inside the compute container and passed `python validate.py --compare`.
- Full FMIP achieved lower mean relative gap (`0.014`) than no-guidance FMIP (`0.036`), integer-only flow (`0.139`), and greedy SL baseline (`0.144`) while keeping feasible rate `1.0`.
- The result supports the paper's central claim pattern on the scaled benchmark: joint mixed-variable generation with holistic guidance improves primal solution quality without sacrificing feasibility.

## Stop Justification
- Continuation audit reset the active milestone to `method_runs`.
- A scoring-scale issue was found and fixed: absolute objective and absolute primal-gap metrics were removed from the gym score because the scaled synthetic benchmark has different objective magnitudes from the paper's IP table. The next submitted job will rerun reproduction and validation before restoring `core_claim`.
