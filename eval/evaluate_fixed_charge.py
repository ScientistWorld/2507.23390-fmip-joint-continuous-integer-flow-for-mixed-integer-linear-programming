"""Evaluate prediction artifacts for the fixed-charge MILP benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def read_predictions(path: str | Path) -> dict[str, dict]:
    preds = {}
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            preds[item["id"]] = item
    return preds


def load_instances(path: str | Path, split: str | None = None) -> list[dict]:
    rows = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            if split is None or item["split"] == split:
                rows.append(item)
    return rows


def clip(value: float, lower: float, upper: float) -> float:
    return min(max(value, lower), upper)


def evaluate_solution(instance: dict, y, x) -> dict[str, float]:
    cap = [float(v) for v in instance["capacity"]]
    fixed = [float(v) for v in instance["fixed_cost"]]
    var = [float(v) for v in instance["variable_cost"]]
    demand = float(instance["demand"])

    y_vals = [float(v) for v in y]
    x_vals = [float(v) for v in x]
    y_round = [float(round(clip(v, 0.0, 1.0))) for v in y_vals]
    x_clip = [clip(v, 0.0, c) for v, c in zip(x_vals, cap)]

    demand_violation = max(0.0, demand - sum(x_clip))
    capacity_violation = sum(max(0.0, xv - c * yv) for xv, c, yv in zip(x_clip, cap, y_round))
    binary_violation = sum(abs(v - rv) for v, rv in zip(y_vals, y_round))
    violation = float(demand_violation + capacity_violation + binary_violation)
    obj = float(sum(c * v for c, v in zip(fixed, y_round)) + sum(c * v for c, v in zip(var, x_clip)))
    penalized_obj = obj + 100.0 * violation
    opt = float(instance["optimal_obj"])
    return {
        "relative_gap": abs(penalized_obj - opt) / (abs(opt) + 1.0),
        "constraint_violation": violation,
        "is_feasible": float(violation <= 1e-5),
    }


def mean(values: list[float]) -> float:
    return float(sum(values) / len(values))


def median(values: list[float]) -> float:
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2:
        return float(ordered[mid])
    return float((ordered[mid - 1] + ordered[mid]) / 2.0)


def quantile(values: list[float], q: float) -> float:
    ordered = sorted(values)
    pos = (len(ordered) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(ordered) - 1)
    if lo == hi:
        return float(ordered[lo])
    weight = pos - lo
    return float(ordered[lo] * (1.0 - weight) + ordered[hi] * weight)


def summarize(data_path: str, pred_path: str) -> dict[str, float]:
    instances = load_instances(data_path, "test")
    preds = read_predictions(pred_path)
    missing = [inst["id"] for inst in instances if inst["id"] not in preds]
    if missing:
        preview = ", ".join(missing[:5])
        raise ValueError(
            f"{pred_path} is missing predictions for {len(missing)} test instances "
            f"(first missing IDs: {preview}). Regenerate predictions for the current data file."
        )
    rows = []
    for inst in instances:
        pred = preds[inst["id"]]
        rows.append(evaluate_solution(inst, pred["y"], pred["x"]))
    relative_gaps = [r["relative_gap"] for r in rows]
    violations = [r["constraint_violation"] for r in rows]
    feasible = [r["is_feasible"] for r in rows]
    # The local benchmark is a scale replacement for the paper's IP setting,
    # so only normalized quality and feasibility metrics are part of the gym
    # score. Absolute objectives/gaps are intentionally not emitted because
    # their magnitudes depend on the synthetic cost scale.
    return {
        "mean_relative_gap": mean(relative_gaps),
        "median_relative_gap": median(relative_gaps),
        "tail_relative_gap_q90": quantile(relative_gaps, 0.9),
        "near_optimal_rate": mean([float(gap <= 0.02) for gap in relative_gaps]),
        "mean_constraint_violation": mean(violations),
        "max_constraint_violation": float(max(violations)),
        "feasible_rate": mean(feasible),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/fixed_charge_instances.jsonl")
    parser.add_argument("--fmip", default="outputs/fmip_predictions.jsonl")
    parser.add_argument("--integer-only", default="outputs/integer_only_predictions.jsonl")
    parser.add_argument("--no-guidance", default="outputs/no_guidance_predictions.jsonl")
    parser.add_argument("--greedy", default="outputs/greedy_predictions.jsonl")
    parser.add_argument("--output", default="scoring/scores.json")
    parser.add_argument(
        "--experiment-name",
        default="fixed_charge_core",
        help="Experiment key to write in the scores file.",
    )
    parser.add_argument("--allow-partial", action="store_true", help="Score available artifacts without requiring every reference method.")
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=["fmip_full", "fmip_no_guidance", "integer_only_flow", "sl_baseline"],
        default=["fmip_full", "fmip_no_guidance", "integer_only_flow", "sl_baseline"],
        help=(
            "Subset of method names to write to scoring/scores.json. The default "
            "writes the scale-consistent core comparison: FMIP and its "
            "no-guidance ablation. Pass additional method names for diagnostic "
            "local comparisons."
        ),
    )
    args = parser.parse_args()

    results = {}
    paths = {
        "fmip_full": args.fmip,
        "fmip_no_guidance": args.no_guidance,
        "integer_only_flow": args.integer_only,
        "sl_baseline": args.greedy,
    }
    paths = {name: paths[name] for name in args.methods}
    for name, path in paths.items():
        if Path(path).exists():
            results[name] = summarize(args.data, path)
        elif not args.allow_partial:
            raise FileNotFoundError(f"Missing prediction artifact for {name}: {path}")

    scores = {"experiments": {args.experiment_name: {"results": results}}}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.output).open("w", encoding="utf-8") as f:
        json.dump(scores, f, indent=2)


if __name__ == "__main__":
    main()
