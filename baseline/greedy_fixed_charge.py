"""Hand-written greedy baseline for the multi-commodity fixed-charge benchmark.

Ranks facilities by amortised cost per unit of useful supply,
``(f_i / cap_i + c_i) / sum_k yields[i, k] * D_k / supply_k``, and opens them
in that order until every commodity demand can be covered.  No learning.

    python -m baseline.greedy_fixed_charge --instances IN --output OUT
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from data.fixed_charge_milp import load_instances


def solve_greedy(params: dict) -> list[int]:
    cap = np.asarray(params["capacity"], dtype=float)
    fixed = np.asarray(params["fixed_cost"], dtype=float)
    unit = np.asarray(params["unit_cost"], dtype=float)
    yields = np.asarray(params["yields"], dtype=float)
    demand = np.asarray(params["demand"], dtype=float)
    total_supply = yields.T @ cap
    usefulness = yields @ (demand / np.maximum(total_supply, 1e-9))
    score = (fixed / cap + unit) / np.maximum(usefulness, 1e-9)
    y = np.zeros(len(cap))
    supply = np.zeros(len(demand))
    for i in np.argsort(score, kind="stable"):
        if np.all(supply >= demand * (1.0 + 1e-9) + 1e-9):
            break
        y[i] = 1.0
        supply += yields[i] * cap[i]
    return [int(v) for v in y]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--instances", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.output).open("w", encoding="utf-8") as f:
        for inst in load_instances(args.instances):
            f.write(json.dumps({"id": inst["id"], "y": solve_greedy(inst["params"])}) + "\n")


if __name__ == "__main__":
    main()
