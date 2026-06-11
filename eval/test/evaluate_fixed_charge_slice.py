"""Held-out test-slice evaluator for fixed-charge MILP prediction artifacts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from data.fixed_charge_milp import evaluate_solution, load_instances


SLICE_NAME = "test"
SOURCE_SPLIT = "test"
SPLIT_SEED = "fixed-charge-eval-split-v1"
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


def stable_rank(instance_id: str) -> str:
    return hashlib.sha256(f"{SPLIT_SEED}:{instance_id}".encode("utf-8")).hexdigest()


def slice_instances(data_path: str | Path) -> list[dict]:
    instances = sorted(load_instances(data_path, SOURCE_SPLIT), key=lambda item: stable_rank(item["id"]))
    midpoint = len(instances) // 2
    return sorted(instances[midpoint:], key=lambda item: item["id"])


def summarize(instances: list[dict], pred_path: str | Path) -> dict[str, float]:
    preds = read_predictions(pred_path)
    missing = [inst["id"] for inst in instances if inst["id"] not in preds]
    if missing:
        preview = ", ".join(missing[:5])
        raise ValueError(
            f"{pred_path} is missing predictions for {len(missing)} {SLICE_NAME} instances "
            f"(first missing IDs: {preview}). Regenerate predictions for the current data file."
        )

    rows = []
    for inst in instances:
        pred = preds[inst["id"]]
        rows.append(evaluate_solution(inst, pred["y"], pred["x"]))

    relative_gaps = np.asarray([row["relative_gap"] for row in rows], dtype=float)
    violations = np.asarray([row["constraint_violation"] for row in rows], dtype=float)
    feasible = np.asarray([row["is_feasible"] for row in rows], dtype=float)
    return {
        "mean_relative_gap": float(np.mean(relative_gaps)),
        "median_relative_gap": float(np.median(relative_gaps)),
        "tail_relative_gap_q90": float(np.quantile(relative_gaps, 0.9)),
        "near_optimal_rate": float(np.mean(relative_gaps <= 0.02)),
        "mean_constraint_violation": float(np.mean(violations)),
        "max_constraint_violation": float(np.max(violations)),
        "feasible_rate": float(np.mean(feasible)),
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


def train_score_methods(path: str | Path) -> list[str] | None:
    path = Path(path)
    if not path.exists():
        return None
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    try:
        results = data["experiments"][EXPERIMENT_NAME]["results"]
    except KeyError as exc:
        raise KeyError(f"{path} does not contain experiments.{EXPERIMENT_NAME}.results") from exc
    if not isinstance(results, dict) or not results:
        raise ValueError(f"{path} has no method results for {EXPERIMENT_NAME}")
    return sorted(results)


def method_names(args: argparse.Namespace, paths: dict[str, Path]) -> list[str]:
    train_names = train_score_methods(args.train_scores)
    if train_names is not None:
        if args.methods and set(args.methods) != set(train_names):
            raise ValueError(
                "--methods cannot override scoring/scores_train.json for held-out scoring; "
                "test must score exactly the method entries from the train slice."
            )
        return train_names
    if args.methods:
        return sorted(dict.fromkeys(args.methods))
    return sorted(paths)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/fixed_charge_instances.jsonl")
    parser.add_argument("--fmip", default="outputs/fmip_predictions.jsonl")
    parser.add_argument("--integer-only", default="outputs/integer_only_predictions.jsonl")
    parser.add_argument("--no-guidance", default="outputs/no_guidance_predictions.jsonl")
    parser.add_argument("--greedy", default="outputs/greedy_predictions.jsonl")
    parser.add_argument("--prediction-dir", default="outputs")
    parser.add_argument("--train-scores", default="scoring/scores_train.json")
    parser.add_argument("--output", default="scoring/scores_test.json")
    parser.add_argument("--allow-partial", action="store_true", help="Only applies when no train scores file exists.")
    parser.add_argument("--methods", nargs="+", help="Optional standalone method subset when no train scores file exists.")
    parser.add_argument("legacy_args", nargs="*", help="Accepted for compatibility with scripts/evaluate.sh; ignored by this artifact scorer.")
    args = parser.parse_args()

    instances = slice_instances(args.data)
    paths = discover_prediction_paths(args)
    names = method_names(args, paths)
    if not names:
        raise FileNotFoundError(
            f"No prediction artifacts found under {args.prediction_dir}. "
            "Expected files like outputs/<method>_predictions.jsonl or outputs/<method>/predictions.jsonl."
        )

    train_scores_exist = Path(args.train_scores).exists()
    results = {}
    for name in names:
        path = resolve_prediction_path(name, paths, args.prediction_dir)
        if path is None:
            if args.allow_partial and not train_scores_exist:
                continue
            raise FileNotFoundError(f"Missing prediction artifact for {name}")
        results[name] = summarize(instances, path)

    scores = {
        "_metadata": {
            "slice": SLICE_NAME,
            "source_split": SOURCE_SPLIT,
            "split_seed": SPLIT_SEED,
            "n_instances": len(instances),
            "train_scores": str(args.train_scores),
        },
        "experiments": {EXPERIMENT_NAME: {"results": results}},
    }
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.output).open("w", encoding="utf-8") as f:
        json.dump(scores, f, indent=2)


if __name__ == "__main__":
    main()
