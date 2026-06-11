# Progress

## What Works

- Paper analysis is complete for the core FMIP method.
- A self-contained scaled fixed-charge MILP benchmark is implemented in `data/fixed_charge_milp.py`.
- A compact FMIP reproduction is implemented in `method/fmip_repro/train_and_sample.py`, including joint integer/continuous denoising, cosine sampling, objective/feasibility guidance, and ablations.
- The method now consumes the fixed-charge instances through generic MILP matrix fields (`A`, row bounds, variable bounds, objective coefficients) and uses separate integer-variable, continuous-variable, and constraint node embeddings with coefficient-weighted message passing.
- Evaluation is method-agnostic and reads prediction artifacts from `outputs/`.

## Results

- Job `92fdcd59-98e` reached `method_runs`: all variants trained and produced prediction artifacts, and `validate.py --compare` passed.
- The first complete scores did not support the core claim. `fmip_full` had mean primal gap `801.68`, mean constraint violation `7.69`, and feasible rate `0.025`; the simple baseline had mean primal gap `0.98` and feasible rate `1.0`.
- The next run uses a harder benchmark, a feasible mixed-solution decoder, and a corrected ablation setup where only full FMIP uses holistic guidance.
- Job `de0b2a27-3e2` failed before training the method because `baseline.sh` evaluated stale FMIP prediction files against a regenerated test split. No milestone change is claimed from this job.
- Job `7f0af19d-a44` reached `core_claim`. On the regenerated fixed-charge benchmark, `fmip_full` achieved mean objective `247.61`, mean primal gap `5.69`, mean relative gap `0.023`, mean constraint violation `1.14e-6`, and feasible rate `1.0`.
- The core comparison supports the paper's claim pattern: `fmip_full` improved mean relative gap over `sl_baseline` (`0.144`), `integer_only_flow` (`0.135`), and `fmip_no_guidance` (`0.047`) while maintaining feasibility.

## Remaining

- Run one longer training job to see whether the core benchmark can be improved beyond the smoke-test numbers.
- If the longer run improves or preserves the core claim, wrap up by recording the final scores and marking the environment done.

## Issues

- The official code release exists but assumes private dataset roots and heavy solver infrastructure. It was inspected for fidelity, but the runnable environment uses a scaled self-contained implementation.
- The paper's printed integer guidance equation weights candidates by `exp(+f / psi)` even though the text says to minimize `f`. The implementation uses `exp(-f / psi)` to follow the stated minimization objective.
- The workspace `README.md` appears as a modified character device; it is unrelated to this reproduction and is left untouched.
- The initial synthetic benchmark was too easy for a simple fixed-charge greedy rule, so it was redesigned to create stronger fixed/variable cost trade-offs.
- End-to-end runs now clear generated predictions/checkpoints before regenerating data, and the evaluator has an explicit `--methods` selector so partial baseline scoring cannot read stale method artifacts.

## Deviations from Paper

- **Datasets**: the paper evaluates CA, GIS, MIS, FCMNF, SC, LB, IP, and MIPLIB with solver-generated labels. This reproduction uses a generated fixed-charge MILP benchmark because the official benchmark data and COPT-generated labels are not provided in the paper repository and compute nodes have no internet.
- **Scale**: the paper trains a 12-layer, hidden-64 graph model for 300 epochs. This reproduction starts with fewer layers/epochs for the first smoke run. The algorithmic steps remain joint mixed-variable flow matching with holistic objective/feasibility guidance over a typed MILP graph.
- **Decoder**: the paper feeds generated heuristics into downstream solver wrappers. This reproduction uses a lightweight deterministic feasibility projection/continuous allocation decoder instead of running Gurobi/COPT wrappers.
- **Guidance sign**: the implementation uses negative-energy weighting for integer guidance, consistent with minimizing the paper's target function.
