"""Greedy fixed-charge MILP baseline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from data.fixed_charge_milp import load_instances


def solve_greedy(instance: dict) -> dict:
    cap = np.asarray(instance["capacity"], dtype=float)
    fixed = np.asarray(instance["fixed_cost"], dtype=float)
    var = np.asarray(instance["variable_cost"], dtype=float)
    demand = float(instance["demand"])
    # Deliberately simple baseline: fill cheapest variable-cost facilities
    # first. It ignores the fixed-charge/capacity trade-off that makes this
    # MILP non-trivial.
    score = var
    y = np.zeros_like(cap)
    x = np.zeros_like(cap)
    remaining = demand
    for i in np.argsort(score):
        if remaining <= 1e-8:
            break
        y[i] = 1.0
        take = min(float(cap[i]), remaining)
        x[i] = take
        remaining -= take
    return {"id": instance["id"], "y": y.tolist(), "x": x.tolist()}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/fixed_charge_instances.jsonl")
    parser.add_argument("--output", default="outputs/greedy_predictions.jsonl")
    args = parser.parse_args()
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.output).open("w", encoding="utf-8") as f:
        for inst in load_instances(args.data, "test"):
            f.write(json.dumps(solve_greedy(inst)) + "\n")


if __name__ == "__main__":
    main()
