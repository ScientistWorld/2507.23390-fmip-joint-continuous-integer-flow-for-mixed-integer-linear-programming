"""Evaluate prediction artifacts for the fixed-charge MILP benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

EXPERIMENT_NAME = "fixed_charge_core"
STEM_ALIASES = {
    "fmip": "fmip_full",
    "no_guidance": "fmip_no_guidance",
    "integer_only": "integer_only_flow",
    "greedy": "sl_baseline",
}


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


def canonical_name(path: Path) -> str:
    stem = path.stem
    if stem.endswith("_predictions"):
        stem = stem[: -len("_predictions")]
    return STEM_ALIASES.get(stem, stem)


def discover_prediction_paths(args: argparse.Namespace) -> dict[str, Path]:
    paths: dict[str, Path] = {}
    legacy_paths = {
        "fmip_full": Path(args.fmip),
        "fmip_no_guidance": Path(args.no_guidance),
        "integer_only_flow": Path(args.integer_only),
        "sl_baseline": Path(args.greedy),
    }
    for name, path in legacy_paths.items():
        if path.exists():
            paths[name] = path

    prediction_dir = Path(args.prediction_dir)
    if prediction_dir.exists():
        for path in sorted(prediction_dir.glob("*_predictions.jsonl")):
            paths.setdefault(canonical_name(path), path)
        for path in sorted(prediction_dir.glob("*/predictions.jsonl")):
            paths.setdefault(path.parent.name, path)

    return paths


def resolve_prediction_path(method_name: str, paths: dict[str, Path], prediction_dir: str | Path) -> Path | None:
    if method_name in paths:
        return paths[method_name]
    prediction_dir = Path(prediction_dir)
    candidates = [
        prediction_dir / f"{method_name}_predictions.jsonl",
        prediction_dir / method_name / "predictions.jsonl",
    ]
    for path in candidates:
        if path.exists():
            return path
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/fixed_charge_instances.jsonl")
    parser.add_argument("--fmip", default="outputs/fmip_predictions.jsonl")
    parser.add_argument("--integer-only", default="outputs/integer_only_predictions.jsonl")
    parser.add_argument("--no-guidance", default="outputs/no_guidance_predictions.jsonl")
    parser.add_argument("--greedy", default="outputs/greedy_predictions.jsonl")
    parser.add_argument("--prediction-dir", default="outputs")
    parser.add_argument("--output", default="scoring/scores.json")
    parser.add_argument(
        "--experiment-name",
        default=EXPERIMENT_NAME,
        help="Experiment key to write in the scores file.",
    )
    parser.add_argument("--allow-partial", action="store_true", help="Score available artifacts without requiring every reference method.")
    parser.add_argument(
        "--methods",
        nargs="+",
        default=None,
        help=(
            "Optional method-name subset. By default every prediction artifact "
            "under --prediction-dir is scored. Artifacts may be named "
            "outputs/<method>_predictions.jsonl or outputs/<method>/predictions.jsonl."
        ),
    )
    args = parser.parse_args()

    paths = discover_prediction_paths(args)
    names = sorted(dict.fromkeys(args.methods)) if args.methods else sorted(paths)
    if not names:
        raise FileNotFoundError(
            f"No prediction artifacts found under {args.prediction_dir}. "
            "Expected files like outputs/<method>_predictions.jsonl or outputs/<method>/predictions.jsonl."
        )

    results = {}
    for name in names:
        path = resolve_prediction_path(name, paths, args.prediction_dir)
        if path is not None:
            results[name] = summarize(args.data, path)
        elif not args.allow_partial:
            raise FileNotFoundError(f"Missing prediction artifact for {name}")

    scores = {"experiments": {args.experiment_name: {"results": results}}}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.output).open("w", encoding="utf-8") as f:
        json.dump(scores, f, indent=2)


if __name__ == "__main__":
    main()
