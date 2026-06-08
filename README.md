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

---

# Problem Definition

## Research Question

Can a learned heuristic produce high-quality complete assignments for mixed-integer linear programs, including both discrete and continuous decision variables, so that a solver or evaluator can quickly obtain low-gap feasible primal solutions?

## Why It Matters

MILPs are central to scheduling, allocation, network design, and supply-chain planning, but exact solution can be slow. Better primal heuristics can reduce search effort and provide useful feasible decisions under tight time budgets.

## Success Criteria

A successful system returns complete mixed-variable assignments with low objective gap to the best known solution, low or zero constraint violation, and useful performance beyond simple heuristics that ignore the coupling between binary and continuous variables.

---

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

---

# Evaluation

## Metrics

- **Objective value**: the MILP objective of the predicted complete assignment.
- **Primal gap**: absolute difference between the penalized predicted objective and the best known objective. Lower is better.
- **Relative gap**: primal gap divided by `|best_known| + 1`. Lower is better.
- **Constraint violation**: total violation of demand, capacity-coupling, bound, and integrality constraints. Lower is better.
- **Feasible rate**: fraction of instances with violation at most `1e-5`. Higher is better.

## Baselines and Targets

The paper reports that the proposed learning heuristic lowers primal gaps against supervised and generative baselines, with its IP ablation showing lower gap for the full system than variants without guidance or without continuous-variable modeling. This reproduction uses a scaled fixed-charge MILP benchmark where the same success pattern is expected: the full learned heuristic should beat a greedy feasible baseline, an integer-only learned variant, and an unguided variant while maintaining feasibility.

## Evaluation Protocol

Run `scripts/reproduce.sh` to generate the fixed train/validation/test split, train all reproduced methods, produce prediction artifacts in `outputs/`, and write `scoring/scores.json`. The evaluator only reads prediction artifacts and `data/fixed_charge_instances.jsonl`; it does not import from `method/`.

---

# Reproduction Log

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 51m | **GPU**: 0.0h
- **Jobs**: 4 total (0 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-03 09:25] - none
- Read the FMIP paper and extracted the core mixed continuous-integer flow matching method, guidance objective, benchmarks, and ablation targets.
- Inspected the official GitHub implementation, then replaced private-path dependencies with a self-contained scaled fixed-charge MILP benchmark and runnable reproduction scripts.
- Prepared the first end-to-end CPU job; no method milestone is claimed until the job finishes successfully.

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 16m | **GPU**: 0.0h
- **Jobs**: 4 total (0 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-03 09:25] - none
- Read the FMIP paper and extracted the core mixed continuous-integer flow matching method, guidance objective, benchmarks, and ablation targets.
- Inspected the official GitHub implementation, then replaced private-path dependencies with a self-contained scaled fixed-charge MILP benchmark and runnable reproduction scripts.
- Prepared the first end-to-end CPU job; no method milestone is claimed until the job finishes successfully.

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 15m | **GPU**: 0.0h
- **Jobs**: 4 total (0 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-03 09:25] - none
- Read the FMIP paper and extracted the core mixed continuous-integer flow matching method, guidance objective, benchmarks, and ablation targets.
- Inspected the official GitHub implementation, then replaced private-path dependencies with a self-contained scaled fixed-charge MILP benchmark and runnable reproduction scripts.
- Prepared the first end-to-end CPU job; no method milestone is claimed until the job finishes successfully.

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 15m | **GPU**: 0.0h
- **Jobs**: 4 total (0 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-03 09:25] - none
- Read the FMIP paper and extracted the core mixed continuous-integer flow matching method, guidance objective, benchmarks, and ablation targets.
- Inspected the official GitHub implementation, then replaced private-path dependencies with a self-contained scaled fixed-charge MILP benchmark and runnable reproduction scripts.
- Prepared the first end-to-end CPU job; no method milestone is claimed until the job finishes successfully.

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 15m | **GPU**: 0.0h
- **Jobs**: 4 total (0 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-03 09:25] - none
- Read the FMIP paper and extracted the core mixed continuous-integer flow matching method, guidance objective, benchmarks, and ablation targets.
- Inspected the official GitHub implementation, then replaced private-path dependencies with a self-contained scaled fixed-charge MILP benchmark and runnable reproduction scripts.
- Prepared the first end-to-end CPU job; no method milestone is claimed until the job finishes successfully.

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 15m | **GPU**: 0.0h
- **Jobs**: 4 total (0 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-03 09:25] - none
- Read the FMIP paper and extracted the core mixed continuous-integer flow matching method, guidance objective, benchmarks, and ablation targets.
- Inspected the official GitHub implementation, then replaced private-path dependencies with a self-contained scaled fixed-charge MILP benchmark and runnable reproduction scripts.
- Prepared the first end-to-end CPU job; no method milestone is claimed until the job finishes successfully.

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 15m | **GPU**: 0.0h
- **Jobs**: 4 total (0 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-03 09:25] - none
- Read the FMIP paper and extracted the core mixed continuous-integer flow matching method, guidance objective, benchmarks, and ablation targets.
- Inspected the official GitHub implementation, then replaced private-path dependencies with a self-contained scaled fixed-charge MILP benchmark and runnable reproduction scripts.
- Prepared the first end-to-end CPU job; no method milestone is claimed until the job finishes successfully.

</details>

### Iteration 1: gpt-5.5
- **Milestone**: `none` | **Status**: error
- **Working time**: 15m | **GPU**: 0.0h
- **Jobs**: 4 total (0 completed, 2 failed)

<details>
<summary>Progress Log</summary>

### [2026-06-03 09:25] - none
- Read the FMIP paper and extracted the core mixed continuous-integer flow matching method, guidance objective, benchmarks, and ablation targets.
- Inspected the official GitHub implementation, then replaced private-path dependencies with a self-contained scaled fixed-charge MILP benchmark and runnable reproduction scripts.
- Prepared the first end-to-end CPU job; no method milestone is claimed until the job finishes successfully.

</details>


---

# Reproduction Milestones

**Current: none**

## Stop Justification
- Completed at milestone `none`.
