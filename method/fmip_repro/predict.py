"""Generate integer assignments with a trained FMIP / ablation / SL checkpoint.

    python -m method.fmip_repro.predict --checkpoint C --instances IN --output OUT [--config cfg.json]

Inference settings (12 cosine steps, 32 guidance samples; guidance
gamma / rho / psi selected on validation, see select_guidance.py) can be
overridden on the command line or by a JSON config whose keys match the
option names.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from data.fixed_charge_milp import load_instances

from .flow import predict
from .model import FMIPNet

DEFAULTS = {
    "guidance": True,
    "steps": 12,
    "samples": 32,
    "psi": 1.0,
    "rho": 0.1,
    "gamma": 50.0,
    "repair": True,
    "best_of": 1,
    "seed": 0,
    "obj_weight": 1.0,
    "adaptive_alpha": 1.0,
    "cont_guidance": "state",
}


def load_model(path: str | Path) -> tuple[FMIPNet, dict]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    model = FMIPNet(hidden=cfg["hidden"], layers=cfg["layers"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model, cfg


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--instances", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--config", default=None)
    parser.add_argument("--guidance", type=int, default=None)
    parser.add_argument("--steps", type=int, default=None)
    parser.add_argument("--samples", type=int, default=None)
    parser.add_argument("--psi", type=float, default=None)
    parser.add_argument("--rho", type=float, default=None)
    parser.add_argument("--gamma", type=float, default=None)
    parser.add_argument("--repair", type=int, default=None)
    parser.add_argument("--best-of", dest="best_of", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--obj-weight", dest="obj_weight", type=float, default=None)
    parser.add_argument("--adaptive-alpha", dest="adaptive_alpha", type=float, default=None)
    parser.add_argument("--cont-guidance", dest="cont_guidance", choices=["state", "prediction"], default=None)
    args = parser.parse_args()
    torch.set_num_threads(1)
    settings = dict(DEFAULTS)
    if args.config:
        settings.update({k: v for k, v in json.loads(Path(args.config).read_text()).items() if k in DEFAULTS})
    settings.update({k: getattr(args, k) for k in DEFAULTS if getattr(args, k) is not None})
    model, cfg = load_model(args.checkpoint)
    instances = load_instances(args.instances)
    preds = predict(
        model,
        instances,
        kind=cfg["kind"],
        guidance=bool(settings["guidance"]),
        steps=int(settings["steps"]),
        n_samples=int(settings["samples"]),
        psi=float(settings["psi"]),
        rho=float(settings["rho"]),
        gamma=float(settings["gamma"]),
        repair=bool(settings["repair"]),
        best_of=int(settings["best_of"]),
        seed=int(settings["seed"]),
        obj_weight=float(settings["obj_weight"]),
        adaptive_alpha=float(settings["adaptive_alpha"]),
        cont_guidance=str(settings["cont_guidance"]),
    )
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with Path(args.output).open("w", encoding="utf-8") as f:
        for p in preds:
            f.write(json.dumps(p) + "\n")


if __name__ == "__main__":
    main()
