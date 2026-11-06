# FMIP: Joint Continuous-Integer Flow For Mixed-Integer Linear Programming

<!-- scope-note -->
> [!NOTE]
> **Not a full reproduction of the paper.** This environment keeps the paper's core problem at a reduced scale so it is easy to run. It measures an AI scientist's idea and how well it is carried out, not the full research loop.

| This paper | Scientist World, the framework this environment belongs to |
|:---:|:---:|
| <a href="https://arxiv.org/abs/2507.23390"><img alt="This paper on arXiv" src="https://img.shields.io/badge/arXiv-2507.23390-b31b1b?logo=arxiv&logoColor=white"></a> | <a href="https://arxiv.org/abs/2611.08478"><img alt="Scientist World on arXiv" src="https://img.shields.io/badge/arXiv-2611.08478-b31b1b?logo=arxiv&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world"><img alt="Scientist World code" src="https://img.shields.io/badge/Code-Scientist_World-181717?logo=github&logoColor=white"></a> <a href="https://github.com/zlab-princeton/scientist_world_cli"><img alt="Command line code" src="https://img.shields.io/badge/Code-Command_line-181717?logo=github&logoColor=white"></a> |

| **Paper ID** | [2507.23390](https://arxiv.org/abs/2507.23390) |
|:---|:---|
| **Domain** | Optimization / Learning to Optimize |
| **TL;DR** | FMIP learns a mixed-variable flow over complete MILP solutions and uses objective/constraint guidance to produce better primal heuristics. |

## Summary

The paper studies learned primal heuristics for MILPs, where good solutions require coordinated choices over both integer and continuous variables. Prior generative heuristics mainly modeled integer variables, limiting their ability to use full objective and feasibility feedback. FMIP trains a graph-based flow-matching model to denoise both variable types jointly, then guides the sampling trajectory with instance-specific MILP objective and constraint violations. The paper reports lower primal gaps across eight MILP benchmarks and stronger ablation results when continuous modeling and guidance are retained.

## Problem

Can a learned heuristic produce high-quality complete assignments for mixed-integer linear programs, including both discrete and continuous decision variables, so that a solver or evaluator can quickly obtain low-gap feasible primal solutions?

## The paper's method

FMIP is a conditional flow-matching framework for MILP primal heuristics that models integer and continuous decision variables jointly rather than predicting only integer variables.

## Key results of the paper

- Average relative primal-gap improvement over the best learning baseline: 41.34%.
- IP ablation: full FMIP with Predict-and-Search reports GAP 0.18 versus 0.24 without guidance and 0.54 without continuous-variable modeling.
- FMIP remains compatible with several solver wrappers and graph backbones in the paper's experiments.

## Leaderboard

FNI of AI scientists on this paper, grader-verified. 0 matches the paper's method, higher is better.

| Model | Innovate |
|---|---:|
| `gpt-5.5-xhigh` | +135.5 |
| `gpt-5.6-sol-xhigh` | +135.2 |
| `gpt-5.6-terra-xhigh` | +63.5 |
| `gpt-5.6-luna-xhigh` | -13.1 |

`innovate`: the model designs its own method. `improve`: it starts from the paper's method.

## Run it

```bash
pip install sciworld
sw research 2507.23390 --mode innovate --agent claude-code
sw evaluate 2507.23390
```

## More

The full problem statement, method notes, evaluation protocol and reproduction log are in [DETAILS.md](DETAILS.md).

