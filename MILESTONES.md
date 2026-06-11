# Reproduction Milestones

**Current: core_claim_plus**

## Progress Log

### [2026-06-11 06:20] - core_claim_plus
- Completed final verification of folder structure, method/problem separation, scoring, reusable evaluators, and train/test split artifacts.
- Removed generated trajectory/job/example artifacts from version control.
- Confirmed lightweight validation and evaluation scripts pass; milestone remains `core_claim_plus`.

### [2026-06-11 06:12] - core_claim_plus
- Fixed a packaging audit issue: the main target/experiment documents now list only `fixed_charge_core`, matching `reference.json` and `scores.json`.
- Extended `scripts/reproduce.sh` cleanup to remove all generated score artifacts before a fresh run.
- Refreshed `scoring/baseline_scores.json` to the current seven-metric schema.

### [2026-06-11 06:11] - core_claim_plus
- Fixed a scoring-reference scale mismatch: `reference.json` now documents that the gym uses normalized local synthetic-benchmark gaps rather than directly comparable paper-table GAP units.
- Re-ran `python validate.py` and `python validate.py --compare`; both passed.

### [2026-06-11 06:10] - core_claim_plus
- Expanded the scored contract to include median gap, q90 tail gap, near-optimal rate, max violation, integer-only flow, and greedy baseline artifacts.
- Verified deterministic visible/held-out split scoring: full FMIP keeps feasible rate 1.0 and improves mean relative gap over no-guidance on both slices (`0.0137` vs. `0.0350` train slice, `0.0140` vs. `0.0366` held-out slice).
- Removed optimal mixed assignments from validation/test rows in the tracked dataset while preserving training labels and optimal objective values for gap scoring.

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
- Completed at milestone `core_claim_plus`.
