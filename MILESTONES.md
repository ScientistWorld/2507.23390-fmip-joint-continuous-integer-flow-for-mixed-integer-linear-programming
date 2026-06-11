# Reproduction Milestones

**Current: core_claim**

## Progress Log

### [2026-06-11 05:32] - core_claim
- Continued from a reset `method_runs` audit and re-read the method, data generator, evaluator, scripts, scoring files, and briefing.
- Confirmed the implementation is a recognizable scaled FMIP reproduction, not a surrogate: it jointly models integer and continuous variables, uses MILP graph message passing, and applies objective/feasibility guidance during inference.
- Confirmed evaluation is method-independent and scores prediction artifacts rather than regenerating the method.
- Restored `core_claim` for the scaled fixed-charge benchmark; this does not claim coverage of the paper's full eight-benchmark solver suite.

### [2026-06-11 05:29] - core_claim
- Implemented a scaled FMIP reproduction for a mixed binary-continuous fixed-charge MILP benchmark.
- Verified the actual FMIP computation runs end-to-end: typed MILP graph message passing, joint integer/continuous flow matching, rate-style integer sampling, continuous flow updates, and holistic objective/feasibility guidance.
- Final scored run shows full FMIP improves mean relative gap over the no-guidance ablation while maintaining feasibility (`fmip_full` 0.0138 vs. `fmip_no_guidance` 0.0358, feasible rate 1.0 for both).
- `python validate.py --compare` passed in the packaged environment.

## Stop Justification
- Completed at milestone `core_claim`.
