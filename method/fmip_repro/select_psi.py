"""Select the guidance temperature psi on the public validation split.

The paper selects psi from {0.1, 1, 10} by validation performance (App. D.4).
Validation gap is computed with the public LP completion and the stored
best-known objectives of the validation rows.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from data.fixed_charge_milp import complete_continuous, load_instances, objective_value

from .flow import predict
from .predict import load_model


def mean_gap(instances: list[dict], preds: list[dict]) -> float:
    by_id = {p["id"]: p["y"] for p in preds}
    gaps = []
    for inst in instances:
        y = np.asarray(by_id[inst["id"]], dtype=float)
        x = complete_continuous(inst["params"], y)
        if x is None:
            gaps.append(1.0)
            continue
        obj = objective_value(inst["params"], y, x)
        bks = float(inst["best_known_obj"])
        gaps.append(min(1.0, max(0.0, (obj - bks) / (abs(bks) + 1.0))))
    return float(np.mean(gaps))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--data", default="data/fixed_charge_instances.jsonl")
    parser.add_argument("--psis", type=float, nargs="+", default=[0.1, 1.0, 10.0])
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    model, cfg = load_model(args.checkpoint)
    valid = load_instances(args.data, "valid")
    scores = {}
    for psi in args.psis:
        preds = predict(model, valid, kind=cfg["kind"], guidance=True, psi=psi)
        scores[str(psi)] = mean_gap(valid, preds)
        print(f"[select_psi] psi={psi}: validation mean gap {scores[str(psi)]:.5f}", flush=True)
    best = min(args.psis, key=lambda p: scores[str(p)])
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"psi": best, "validation_mean_gap_by_psi": scores}, indent=2) + "\n")


if __name__ == "__main__":
    main()
