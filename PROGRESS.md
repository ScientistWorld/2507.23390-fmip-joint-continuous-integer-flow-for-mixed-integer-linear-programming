# Progress

## What Works

- Paper analysis is complete for the core FMIP method.
- A self-contained scaled fixed-charge MILP benchmark is implemented in `data/fixed_charge_milp.py`.
- A compact FMIP reproduction is implemented in `method/fmip_repro/train_and_sample.py`, including joint integer/continuous denoising, cosine sampling, objective/feasibility guidance, and ablations.
- The method now consumes the fixed-charge instances through generic MILP matrix fields (`A`, row bounds, variable bounds, objective coefficients) and uses separate integer-variable, continuous-variable, and constraint node embeddings with coefficient-weighted message passing.
- Evaluation is method-agnostic and reads prediction artifacts from `outputs/`.

## Results

- No complete reproduced scores yet. A prior baseline-only artifact existed, but the next submitted job will regenerate all method and ablation outputs and overwrite `scoring/scores.json`.

## Remaining

- Run the first end-to-end job.
- Inspect `scoring/scores.json` and compare full FMIP against greedy, no-guidance, and integer-only variants.
- If full FMIP does not beat the baselines while maintaining feasibility, tune training scale, guidance strength, or benchmark difficulty and resubmit.

## Issues

- The official code release exists but assumes private dataset roots and heavy solver infrastructure. It was inspected for fidelity, but the runnable environment uses a scaled self-contained implementation.
- The paper's printed integer guidance equation weights candidates by `exp(+f / psi)` even though the text says to minimize `f`. The implementation uses `exp(-f / psi)` to follow the stated minimization objective.
- The workspace `README.md` appears as a modified character device; it is unrelated to this reproduction and is left untouched.

## Deviations from Paper

- **Datasets**: the paper evaluates CA, GIS, MIS, FCMNF, SC, LB, IP, and MIPLIB with solver-generated labels. This reproduction uses a generated fixed-charge MILP benchmark because the official benchmark data and COPT-generated labels are not provided in the paper repository and compute nodes have no internet.
- **Scale**: the paper trains a 12-layer, hidden-64 graph model for 300 epochs. This reproduction starts with fewer layers/epochs for the first smoke run. The algorithmic steps remain joint mixed-variable flow matching with holistic objective/feasibility guidance over a typed MILP graph.
- **Guidance sign**: the implementation uses negative-energy weighting for integer guidance, consistent with minimizing the paper's target function.
