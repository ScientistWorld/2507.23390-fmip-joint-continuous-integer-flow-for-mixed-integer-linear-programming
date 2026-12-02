"""Classical (non-learned) heuristics used as baselines / shortcuts in the hardening audit.

All of them search with the problem's own objective, which the gym forbids
for submitted methods (scoring/CONSTRAINTS.md); they are here to measure how
much such search would earn.
"""

from __future__ import annotations

import time

import numpy as np

from data.fixed_charge_milp import complete_continuous, objective_value, solve_exact
from baseline.greedy_fixed_charge import solve_greedy


def cost(params: dict, y) -> float:
    x = complete_continuous(params, y)
    if x is None:
        return float("inf")
    return objective_value(params, y, x)


def lp_relaxation_round(params: dict) -> list[int]:
    from scipy.optimize import linprog

    n = int(params["n_facilities"])
    cap = np.asarray(params["capacity"], dtype=float)
    yields = np.asarray(params["yields"], dtype=float)
    demand = np.asarray(params["demand"], dtype=float)
    c = np.concatenate([params["fixed_cost"], params["unit_cost"]])
    a_cover = np.hstack([np.zeros((len(demand), n)), -yields.T])
    a_link = np.hstack([-np.diag(cap), np.eye(n)])
    res = linprog(c, A_ub=np.vstack([a_cover, a_link]), b_ub=np.concatenate([-demand, np.zeros(n)]),
                  bounds=[(0, 1)] * n + [(0, float(v)) for v in cap], method="highs")
    y = (res.x[:n] > 1e-6).astype(float)
    return [int(v) for v in y]


def local_search(params: dict, y0, max_evals: int, seed: int = 0) -> tuple[list[int], int]:
    """First-improvement flip local search with exact LP evaluation."""
    rng = np.random.default_rng(seed)
    best = np.asarray(y0, dtype=float).copy()
    best_cost = cost(params, best)
    evals = 1
    improved = True
    while improved and evals < max_evals:
        improved = False
        for i in rng.permutation(len(best)):
            y = best.copy()
            y[i] = 1.0 - y[i]
            c = cost(params, y)
            evals += 1
            if c < best_cost - 1e-9:
                best, best_cost, improved = y, c, True
            if evals >= max_evals:
                break
    return [int(v) for v in best], evals


def local_search_swap(params: dict, y0, max_evals: int, seed: int = 0) -> tuple[list[int], int]:
    """Flip + swap (close one, open one) local search with exact LP evaluation."""
    rng = np.random.default_rng(seed)
    best = np.asarray(y0, dtype=float).copy()
    best_cost = cost(params, best)
    evals = 1
    improved = True
    while improved and evals < max_evals:
        improved = False
        moves = [(i, None) for i in range(len(best))]
        opened = np.where(best > 0.5)[0]
        closed = np.where(best < 0.5)[0]
        moves += [(i, j) for i in opened for j in closed]
        for m in rng.permutation(len(moves)):
            i, j = moves[m]
            y = best.copy()
            y[i] = 1.0 - y[i]
            if j is not None:
                y[j] = 1.0 - y[j]
            c = cost(params, y)
            evals += 1
            if c < best_cost - 1e-9:
                best, best_cost, improved = y, c, True
                break
            if evals >= max_evals:
                break
    return [int(v) for v in best], evals


def highs_with_limit(params: dict, seconds: float) -> list[int]:
    sol = solve_exact(params, time_limit=seconds, mip_rel_gap=1e-9)
    return sol["y"]


def timed(fn, *args, **kwargs):
    t0 = time.process_time()
    out = fn(*args, **kwargs)
    return out, time.process_time() - t0


__all__ = ["cost", "lp_relaxation_round", "local_search", "local_search_swap", "highs_with_limit", "solve_greedy", "timed"]
