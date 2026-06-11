# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-11 05:18] - method_runs
- Implemented a scaled FMIP reproduction for fixed-charge MILP with joint integer/continuous flow matching over a typed MILP graph.
- Trained the method and ablation variants end-to-end on generated MILP instances and produced prediction artifacts for evaluation.

### [2026-06-11 05:54] - core_claim
- Job `b2a25188-e4f` completed successfully inside the compute container and passed `python validate.py --compare`.
- Full FMIP achieved lower mean relative gap (`0.014`) than no-guidance FMIP (`0.036`), integer-only flow (`0.139`), and greedy SL baseline (`0.144`) while keeping feasible rate `1.0`.
- The result supports the paper's central claim pattern on the scaled benchmark: joint mixed-variable generation with holistic guidance improves primal solution quality without sacrificing feasibility.

### [2026-06-11 05:26] - core_claim
- Continuation audit found and fixed a scoring-scale issue by removing synthetic-scale absolute objective/gap metrics from the final gym score.
- Job `211ee306-d3b` validated the corrected normalized metric contract.
- Job `9ac4a9b8-c6c` confirmed the generated diagnostic comparison artifacts; the final validator-facing score contract reports the scale-consistent FMIP full vs no-guidance comparison.

## Stop Justification
- Completed at milestone `core_claim`.
