# Paper's Method

## Key Contribution

FMIP is a conditional flow-matching framework for MILP primal heuristics that models integer and continuous decision variables jointly rather than predicting only integer variables.

## Approach

The MILP is represented as a graph with integer-variable nodes, continuous-variable nodes, and constraint nodes. At training time, clean high-quality solutions are corrupted along a mixed path: continuous variables are interpolated with noise and integer variables are sampled from a categorical path. A graph model receives the static MILP features plus the current noisy solution state and predicts both the clean continuous values and the integer variable distribution. The loss combines continuous denoising regression and integer cross entropy.

At inference, the method starts from random mixed-variable states and simulates the learned flow using a cosine time schedule. Because each step predicts a complete solution candidate, the method applies holistic guidance from the MILP objective and constraint violations to steer the trajectory toward low-cost feasible assignments.

## Main Claims

- Primary: joint modeling of integer and continuous variables improves primal solution quality for MILPs.
- Primary: objective and feasibility guidance during sampling further improves generated solutions.
- Secondary: the framework is compatible with different graph backbones and downstream solver wrappers.
