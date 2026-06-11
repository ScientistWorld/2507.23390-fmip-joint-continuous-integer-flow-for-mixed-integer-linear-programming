"""Synthetic fixed-charge MILP benchmark used by the FMIP reproduction.

Each instance has binary activation variables y_i and continuous allocation
variables x_i. Capacity constraints x_i <= cap_i y_i force strong coupling
between the two variable types, which is the phenomenon FMIP targets.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


def make_instance(rng: np.random.Generator, idx: int, n_facilities: int = 16) -> dict:
    cap = rng.integers(3, 24, size=n_facilities).astype(float)
    quality = rng.uniform(0.0, 1.0, size=n_facilities)
    # Low variable-cost facilities tend to have larger fixed charges, so a
    # variable-cost-only greedy rule is feasible but not near-optimal.
    variable_cost = 0.35 + 2.25 * quality + rng.uniform(0.0, 0.35, size=n_facilities)
    fixed_cost = 2.0 + 18.0 * (1.0 - quality) + rng.uniform(0.0, 6.0, size=n_facilities)
    fixed_cost += rng.uniform(0.0, 0.4, size=n_facilities) * cap
    demand = float(rng.uniform(0.36, 0.58) * cap.sum())

    # Variables are ordered [y_0..y_n-1, x_0..x_n-1].
    n = n_facilities
    c = np.concatenate([fixed_cost, variable_cost])
    integrality = np.concatenate([np.ones(n), np.zeros(n)])
    lb = np.zeros(2 * n)
    ub = np.concatenate([np.ones(n), cap])

    rows = []
    lower = []
    upper = []
    demand_row = np.zeros(2 * n)
    demand_row[n:] = 1.0
    rows.append(demand_row)
    lower.append(demand)
    upper.append(np.inf)
    for i in range(n):
        row = np.zeros(2 * n)
        row[i] = -cap[i]
        row[n + i] = 1.0
        rows.append(row)
        lower.append(-np.inf)
        upper.append(0.0)

    constraints = LinearConstraint(np.vstack(rows), np.array(lower), np.array(upper))
    result = milp(
        c=c,
        integrality=integrality,
        bounds=Bounds(lb, ub),
        constraints=constraints,
        options={"time_limit": 20.0, "mip_rel_gap": 1e-8, "disp": False},
    )
    if not result.success:
        raise RuntimeError(f"MILP solve failed for instance {idx}: {result.message}")

    sol = np.asarray(result.x, dtype=float)
    y = np.rint(sol[:n]).astype(float)
    x = np.clip(sol[n:], 0.0, cap)
    instance = {
        "id": f"fc_{idx:05d}",
        "n_facilities": n,
        "capacity": cap.tolist(),
        "fixed_cost": fixed_cost.tolist(),
        "variable_cost": variable_cost.tolist(),
        "demand": demand,
        "optimal_y": y.tolist(),
        "optimal_x": x.tolist(),
        "optimal_obj": float(c @ np.concatenate([y, x])),
    }
    instance.update(milp_matrix_fields(instance))
    return instance


def milp_matrix_fields(instance: dict) -> dict:
    """Return the generic MILP tuple fields for a fixed-charge instance.

    Variables are ordered [binary activation y_0..y_n-1, continuous
    allocation x_0..x_n-1]. Constraints use lower/upper row bounds so the same
    representation covers >= demand and <= capacity-coupling rows.
    """
    cap = np.asarray(instance["capacity"], dtype=float)
    fixed = np.asarray(instance["fixed_cost"], dtype=float)
    var = np.asarray(instance["variable_cost"], dtype=float)
    demand = float(instance["demand"])
    n = int(instance["n_facilities"])
    rows = []
    lower = []
    upper = []
    demand_row = np.zeros(2 * n)
    demand_row[n:] = 1.0
    rows.append(demand_row)
    lower.append(demand)
    upper.append(float("inf"))
    for i in range(n):
        row = np.zeros(2 * n)
        row[i] = -cap[i]
        row[n + i] = 1.0
        rows.append(row)
        lower.append(float("-inf"))
        upper.append(0.0)
    return {
        "A": np.vstack(rows).tolist(),
        "constraint_lower": lower,
        "constraint_upper": upper,
        "var_lower": np.zeros(2 * n).tolist(),
        "var_upper": np.concatenate([np.ones(n), cap]).tolist(),
        "objective": np.concatenate([fixed, var]).tolist(),
        "integer_indices": list(range(n)),
        "continuous_indices": list(range(n, 2 * n)),
    }


def split_name(i: int, n_train: int, n_valid: int) -> str:
    if i < n_train:
        return "train"
    if i < n_train + n_valid:
        return "valid"
    return "test"


def generate_dataset(
    output: Path,
    n_train: int = 240,
    n_valid: int = 40,
    n_test: int = 80,
    n_facilities: int = 16,
    seed: int = 7,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    total = n_train + n_valid + n_test
    with output.open("w", encoding="utf-8") as f:
        for i in range(total):
            instance = make_instance(rng, i, n_facilities=n_facilities)
            split = split_name(i, n_train, n_valid)
            instance["split"] = split
            if split != "train":
                # Public validation/test rows keep the optimum value for gap
                # scoring but not the optimal mixed assignment itself.
                instance.pop("optimal_y")
                instance.pop("optimal_x")
            f.write(json.dumps(instance) + "\n")


def load_instances(path: str | Path, split: str | None = None) -> list[dict]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            if "A" not in item:
                item.update(milp_matrix_fields(item))
            if split is None or item["split"] == split:
                rows.append(item)
    return rows


def evaluate_solution(instance: dict, y, x) -> dict:
    y = np.asarray(y, dtype=float)
    x = np.asarray(x, dtype=float)
    cap = np.asarray(instance["capacity"], dtype=float)
    fixed = np.asarray(instance["fixed_cost"], dtype=float)
    var = np.asarray(instance["variable_cost"], dtype=float)
    demand = float(instance["demand"])
    y_round = np.rint(np.clip(y, 0.0, 1.0))
    x_clip = np.clip(x, 0.0, cap)
    demand_violation = max(0.0, demand - float(x_clip.sum()))
    capacity_violation = np.maximum(0.0, x_clip - cap * y_round).sum()
    binary_violation = np.abs(y - y_round).sum()
    violation = float(demand_violation + capacity_violation + binary_violation)
    obj = float(fixed @ y_round + var @ x_clip)
    penalized_obj = obj + 100.0 * violation
    opt = float(instance["optimal_obj"])
    return {
        "objective": obj,
        "penalized_objective": penalized_obj,
        "primal_gap": abs(penalized_obj - opt),
        "relative_gap": abs(penalized_obj - opt) / (abs(opt) + 1.0),
        "constraint_violation": violation,
        "is_feasible": float(violation <= 1e-5),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/fixed_charge_instances.jsonl")
    parser.add_argument("--n-train", type=int, default=240)
    parser.add_argument("--n-valid", type=int, default=40)
    parser.add_argument("--n-test", type=int, default=80)
    parser.add_argument("--n-facilities", type=int, default=16)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()
    generate_dataset(
        Path(args.output),
        n_train=args.n_train,
        n_valid=args.n_valid,
        n_test=args.n_test,
        n_facilities=args.n_facilities,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
