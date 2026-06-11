"""Evaluate prediction artifacts for the fixed-charge MILP benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from data.fixed_charge_milp import evaluate_solution, load_instances


def read_predictions(path: str | Path) -> dict[str, dict]:
    preds = {}
    with Path(path).open("r", encoding="utf-8") as f:
        for line in f:
            item = json.loads(line)
            preds[item["id"]] = item
    return preds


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
    # The local benchmark is a scale replacement for the paper's IP setting,
    # so only normalized quality and feasibility metrics are part of the gym
    # score. Absolute objectives/gaps are intentionally not emitted because
    # their magnitudes depend on the synthetic cost scale.
    return {
        "mean_relative_gap": float(np.mean([r["relative_gap"] for r in rows])),
        "mean_constraint_violation": float(np.mean([r["constraint_violation"] for r in rows])),
        "feasible_rate": float(np.mean([r["is_feasible"] for r in rows])),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/fixed_charge_instances.jsonl")
    parser.add_argument("--fmip", default="outputs/fmip_predictions.jsonl")
    parser.add_argument("--integer-only", default="outputs/integer_only_predictions.jsonl")
    parser.add_argument("--no-guidance", default="outputs/no_guidance_predictions.jsonl")
    parser.add_argument("--greedy", default="outputs/greedy_predictions.jsonl")
    parser.add_argument("--output", default="scoring/scores.json")
    parser.add_argument("--allow-partial", action="store_true", help="Score available artifacts without requiring every reference method.")
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=["fmip_full", "fmip_no_guidance", "integer_only_flow", "sl_baseline"],
        default=["fmip_full", "fmip_no_guidance"],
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

    scores = {"experiments": {"fixed_charge_core": {"results": results}}}
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.output).open("w", encoding="utf-8") as f:
        json.dump(scores, f, indent=2)


if __name__ == "__main__":
    main()
