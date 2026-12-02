# Paper's Method

## Key Contribution

FMIP is a conditional flow-matching framework for MILP primal heuristics. It models the joint distribution of integer and continuous decision variables, where earlier generative heuristics modelled only the integer ones. Because every sampling step predicts a complete mixed solution, the MILP objective and constraint violations can steer generation ("holistic guidance").

## Approach (as implemented in `method/fmip_repro/`)

- **Graph** (`graph.py`). The graph has three node types: integer variables, continuous variables and constraints. Edges are the nonzeros of `A`, weighted by the coefficients. Variable features are `[objective coefficient, l, u, has_l, has_u, relative bound]` plus the current state value. Constraint features are the row bounds. Continuous columns, rows and the objective are rescaled to O(1).
- **Backbone** (`model.py`). A Tri-GCN, following Appendix C of the paper:
  - TriConv updates the constraints, with gated messages from both variable types.
  - BiConv updates each variable type from the constraints.
  - A time embedding is added to every node at every layer.
  - 12 layers with hidden size 64.
  - An integer head outputs 2 logits; a continuous head outputs a value in the variable's box.
- **Training** (`flow.py`, Eq. 4).
  - Integer path: keep the label with probability t, otherwise resample uniformly.
  - Continuous path: `c_t = t c_1 + (1-t) eps`, projected to the bounds.
  - Loss: `||c_hat - c_1||^2 / (1-t)` plus cross-entropy.
  - Labels are HiGHS-optimal solutions of the 800 training instances.
  - AdamW, learning rate 1e-3 with cosine decay, 150 epochs.
- **Sampling** (Eq. 3). 12 cosine-scheduled steps. Integer variables move with the rate matrix implied by the predicted distribution; continuous variables move with the Euler velocity `(c_hat - c_t)/(1-t)`.
- **Holistic guidance** (Eqs. 5-7, Alg. 1). The target is `f = objective + gamma * sum of squared row violations`.
  - Integer guidance: 32 candidates are drawn from the predicted distribution and the rate matrix is reweighted by `exp(-f/psi)`. The printed Eq. 7 has `+f`; the text minimises `f`, so the minus sign is used.
  - Continuous guidance: a gradient step on the state `c_t` of `f(d_hat, c_hat(G_t))`, taken through the model, followed by a fresh prediction.
  - `gamma`, `rho` and `psi` are selected on the validation split. The paper selects psi on validation; the scale of gamma depends on the normalisation.
  - Adaptive balancing of gamma (Sec. 5.5) is available as `--adaptive-alpha`.
- **Downstream step.** The sampled integer assignment is completed into a feasible covering by opening further facilities in order of model probability. The evaluator then solves the continuous part exactly, as Neural Diving would with every integer fixed.

## Ablations (paper Table 4)

- No guidance.
- No feasibility term (`gamma = 0`).
- No objective term.
- Integer-only flow (no continuous variables, hence no guidance).

The paper's SL baseline is the same backbone trained one-shot with cross-entropy.

## Main Claims

- Joint modelling of integer and continuous variables improves primal solution quality over integer-only generation.
- Objective and feasibility guidance during sampling further improves the generated solutions.
- FMIP outperforms learning baselines (SL and integer-only diffusion) under the same downstream solver.
