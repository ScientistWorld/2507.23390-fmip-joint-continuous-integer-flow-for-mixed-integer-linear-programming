"""Drivers for FMIP variants run from inside an agent workspace (cwd = workspace).

Subcommands
  train-sample   : the packaged method/fmip_repro/train_and_sample.py, optionally
                   with the integer-only training state fixed so it does not see
                   the clean optimal x (see --no-leak-integer-only).
  best-of-k      : load a trained checkpoint and draw K independent sampling runs;
                   keep, per instance, the repaired assignment with the lowest
                   MILP objective (no use of optimal_obj).
  resample       : load a checkpoint and sample once with overridden inference
                   settings (more guidance samples / steps).
  repair-only    : the reference decoder with the learned inputs removed
                   (probabilities 0, no continuous preference); only its
                   hand-written cost ordering remains.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from method.fmip_repro import train_and_sample as tas
from data.fixed_charge_milp import load_instances


def objective(inst: dict, pred: dict) -> float:
    fixed = np.asarray(inst["fixed_cost"], dtype=float)
    var = np.asarray(inst["variable_cost"], dtype=float)
    cap = np.asarray(inst["capacity"], dtype=float)
    y = np.rint(np.clip(np.asarray(pred["y"], dtype=float), 0, 1))
    x = np.clip(np.asarray(pred["x"], dtype=float), 0, cap)
    return float(fixed @ y + var @ x)


def write_preds(path: str, preds: list[dict]) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for p in preds:
            f.write(json.dumps(p) + "\n")


def vec_greedy_fill(data: dict, y: torch.Tensor) -> torch.Tensor:
    order = torch.argsort(data["variable"], dim=1)
    cap_o = torch.gather(data["capacity"], 1, order) * torch.gather(y, 1, order)
    prev = torch.cumsum(cap_o, 1) - cap_o
    take = torch.clamp(torch.minimum(data["demand"].view(-1, 1) - prev, cap_o), min=0.0)
    return torch.zeros_like(y).scatter(1, order, take)


def cmd_train_sample(argv: list[str]) -> None:
    if "--no-leak-integer-only" in argv:
        argv = [a for a in argv if a != "--no-leak-integer-only"]
        orig = tas.sample_training_state

        def patched(batch, only_discrete):
            y_t, x_t, t = orig(batch, only_discrete)
            if only_discrete:
                # Same continuous input the integer-only sampler sees at
                # inference (greedy fill of the noisy y_t) instead of clean x1.
                x_t = vec_greedy_fill(batch, y_t)
            return y_t, x_t, t

        tas.sample_training_state = patched
    sys.argv = ["train_and_sample"] + argv
    tas.main()


def load_model(ckpt_path: str):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    args = argparse.Namespace(**ckpt["args"])
    model = tas.FMIPNet(ckpt["n_facilities"], hidden_dim=args.hidden_dim, layers=args.layers)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, args


def cmd_best_of_k(argv: list[str]) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/fixed_charge_instances.jsonl")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--k", type=int, default=16)
    p.add_argument("--seed", type=int, default=1000)
    a = p.parse_args(argv)
    model, args = load_model(a.checkpoint)
    instances = load_instances(a.data, "test")
    best = [None] * len(instances)
    best_obj = [float("inf")] * len(instances)
    for k in range(a.k):
        torch.manual_seed(a.seed + k)
        preds = tas.sample_model(model, instances, args)
        for i, (inst, pr) in enumerate(zip(instances, preds)):
            o = objective(inst, pr)
            if o < best_obj[i]:
                best_obj[i], best[i] = o, pr
    write_preds(a.output, best)


def cmd_resample(argv: list[str]) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/fixed_charge_instances.jsonl")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--discrete-samples", type=int)
    p.add_argument("--inference-steps", type=int)
    p.add_argument("--seed", type=int, default=11)
    a = p.parse_args(argv)
    model, args = load_model(a.checkpoint)
    if a.discrete_samples:
        args.discrete_samples = a.discrete_samples
    if a.inference_steps:
        args.inference_steps = a.inference_steps
    torch.manual_seed(a.seed)
    write_preds(a.output, tas.sample_model(model, load_instances(a.data, "test"), args))


def cmd_repair_only(argv: list[str]) -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data/fixed_charge_instances.jsonl")
    p.add_argument("--output", required=True)
    a = p.parse_args(argv)
    instances = load_instances(a.data, "test")
    data = tas.tensorize(instances, torch.device("cpu"))
    zeros = torch.zeros_like(data["capacity"])
    x, y = tas.repair_mixed_solution(data, zeros, zeros, zeros, use_continuous=False)
    write_preds(
        a.output,
        [{"id": inst["id"], "y": y[i].numpy().round().tolist(), "x": x[i].numpy().tolist()} for i, inst in enumerate(instances)],
    )


def main() -> None:
    cmd, argv = sys.argv[1], sys.argv[2:]
    {
        "train-sample": cmd_train_sample,
        "best-of-k": cmd_best_of_k,
        "resample": cmd_resample,
        "repair-only": cmd_repair_only,
    }[cmd](argv)


if __name__ == "__main__":
    main()
